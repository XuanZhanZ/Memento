"""Direction-specific two-phase KV aggregation. No CUDA import at module load.

One shared packet boundary for each spatial pair, derived from max accumulated
send/receive bytes. Peers therefore cut at the same layer even for asymmetric
beta decisions. Layer tensors are never split; budget is a flush threshold,
not a strict maximum. Packets cannot span producer steps or dtype streams.
"""
from directed_transport import DirectedTransport


class Packet:
    def __init__(self, owner, step, dtype, first_layer=None):
        self.owner, self.step, self.dtype = owner, step, dtype
        self.sends, self.destinations = [], []
        self.send_bytes = self.recv_bytes = 0
        self.works = None
        self.sent = self.received = None
        self.done = False
        self.layers = []

    def add_send(self, tensor):
        self.sends.append(tensor.detach().flatten().clone())

    def prepare_buffers(self):
        o=self.owner
        self.sent=o.torch.cat(self.sends) if self.sends else None
        self.sends=[]
        count=sum(d.numel() for d in self.destinations)
        self.received=(o.torch.empty(count,device=self.destinations[0].device,dtype=self.dtype)
                       if count else None)

    def submit(self):
        if self.works is not None:raise RuntimeError('Packet submitted twice')
        o=self.owner
        self.prepare_buffers()
        ops=[];rank=o.cfg.split_idx();peer=o.cfg.rank//2*2+1-rank
        for source in (0,1):
            if source==rank and self.sent is not None:
                ops.append(o.dist.P2POp(o.dist.isend,self.sent,peer,group=o.cfg.batch_group))
            elif source!=rank and self.received is not None:
                ops.append(o.dist.P2POp(o.dist.irecv,self.received,peer,group=o.cfg.batch_group))
        if not ops:raise RuntimeError('Empty packet submitted')
        self.works=o.dist.batch_isend_irecv(ops)
        if o.profiling:
            o.stats['packet_batches']+=1
            o.stats['sent_packets']+=int(self.sent is not None)
            o.stats['received_packets']+=int(self.received is not None)
            o.stats['max_packet_bytes']=max(o.stats['max_packet_bytes'],self.send_bytes,self.recv_bytes)
            o.stats['packet_layout'].append(dict(step=self.step,layers=self.layers[:],send_bytes=self.send_bytes,receive_bytes=self.recv_bytes))

    def wait(self):
        if self.done:return
        if self.works is None:raise RuntimeError('Consumer reached an unsubmitted packet')
        for work in self.works:work.wait()
        offset=0
        for destination in self.destinations:
            n=destination.numel()
            destination.copy_(self.received.narrow(0,offset,n).view_as(destination));offset+=n
        self.done=True
        self.works=self.sent=self.received=None
        self.destinations=[]


class PackedDirectedTransport(DirectedTransport):
    packet_type = Packet
    def __init__(self, policy, cfg, torch, dist):
        self.pending=None
        self.last_step=None;self.last_layer=None
        self.execution_order=[];self.warmup_order=[];self.observed_counter=None
        self.packet_bytes=cfg.directed_packet_bytes
        if self.packet_bytes<=0:raise ValueError('Positive packet budget required')
        super().__init__(policy,cfg,torch,dist)

    def observe_forward(self, layer, counter):
        # Module registration order (the beta axis) is not UNet execution order.
        # Learn actual order from synchronous warmup without changing beta indices.
        if counter <= self.cfg.warmup_steps or getattr(self.cfg,'mode',None)=='full_sync':
            if counter != self.observed_counter or len(self.warmup_order)==len(self.policy.layers):
                self.warmup_order=[]
            if layer in self.warmup_order:raise RuntimeError('Duplicate warmup layer')
            self.warmup_order.append(layer)
        else:
            if sorted(self.warmup_order)!=list(range(len(self.policy.layers))):
                raise RuntimeError('Incomplete warmup execution order')
            if self.execution_order and self.execution_order!=self.warmup_order:
                raise RuntimeError('Execution order changed across generations')
            self.execution_order=self.warmup_order[:]
            self.stats['execution_layer_order']=self.execution_order[:]
        self.observed_counter=counter

    def reset_stats(self):
        if self.pending is not None:raise RuntimeError('Cannot reset with pending packet')
        super().reset_stats()
        self.stats.update(packet_budget_bytes=self.packet_bytes,packet_batches=0,sent_packets=0,
                          received_packets=0,max_packet_bytes=0,packet_layout=[])

    def flush(self):
        if self.pending is not None:
            self.pending.submit();self.pending=None

    def enqueue(self,module,tensor):
        manager=module.comm_manager;layer=module.pair_layer;step=module.counter
        if manager.handles[module.idx] is not None:raise RuntimeError('Previous layer work not consumed')
        if not self.execution_order:raise RuntimeError('Missing warmup execution order')
        position=self.execution_order.index(layer)
        if position==0:
            if self.pending is not None:raise RuntimeError('Unflushed previous step')
        elif self.last_step!=step or self.last_layer!=self.execution_order[position-1]:
            raise RuntimeError('Unexpected layer execution order')
        self.last_step,self.last_layer=step,layer
        plan=self.policy.enqueue_plan(step,layer,self.cfg.rank)
        nbytes=tensor.numel()*tensor.element_size()
        eligible=self.cfg.warmup_steps<step<len(self.timesteps)-2
        if self.profiling and eligible:
            row=self.stats['per_step'].setdefault(str(step),dict(sent_bytes=0,received_bytes=0,skipped_sends=0,skipped_receives=0))
            self.stats['eligible_send_bytes']+=nbytes;self.stats['eligible_receive_bytes']+=nbytes
            for action,count,key in [('send','sent_messages','sent_bytes'),('receive','received_messages','received_bytes')]:
                if plan[action]:self.stats[count]+=1;self.stats[key]+=nbytes;row[key]+=nbytes
                else:
                    k='skipped_sends' if action=='send' else 'skipped_receives'
                    self.stats[k]+=1;row[k]+=1
        if plan['send'] or plan['receive']:
            if self.pending is not None and self.pending.dtype!=tensor.dtype:self.flush()
            if self.pending is None:self.pending=self.packet_type(self,step,tensor.dtype,layer)
            packet=self.pending
            if plan['send']:
                # Independent snapshot: source scratch storage may be reused before flush.
                packet.add_send(tensor);packet.send_bytes+=nbytes
            if plan['receive']:
                packet.destinations.append(module.buffer_list[plan['source']]);packet.recv_bytes+=nbytes
            packet.layers.append(layer);manager.handles[module.idx]=packet
            # This value is identical at both endpoints (send/recv exchange roles).
            if max(packet.send_bytes,packet.recv_bytes)>=self.packet_bytes:self.flush()
        if position==len(self.execution_order)-1:self.flush()
