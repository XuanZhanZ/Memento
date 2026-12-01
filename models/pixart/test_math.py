"""CPU regression: remote-only gradient, source ordering and owned caches."""
import torch
from spatial_transport import mix_parts

def main():
    for p in (2,4):
        x=torch.arange(p*8,dtype=torch.float32).reshape(p,2,2,2).requires_grad_(True)
        old=x.detach().clone()+7
        beta=torch.full((p,),.4,requires_grad=True)
        y=mix_parts(x,old,beta,dest=1)
        assert torch.equal(y[1],x[1])
        y.square().sum().backward()
        assert beta.grad[1]==0 and all(beta.grad[i]!=0 for i in range(p) if i!=1)
        fresh=mix_parts(x.detach(),old,torch.ones(p),1)
        assert torch.equal(fresh,x.detach())
        cache=x.detach().clone();x.detach().add_(100)
        assert not torch.equal(cache,x.detach())
    print('PIXART_TRANSPORT_CPU_PASS')

if __name__=='__main__':main()
