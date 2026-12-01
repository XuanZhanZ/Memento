import json,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from memento_runtime import choose_rows,read_manifest
from policy import derive
from unet_policy import PairPolicy

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        (self.root/'model').mkdir();(self.root/'model/model_index.json').write_text('{}')
        self.data=self.root/'data.jsonl'
        self.data.write_text('\n'.join(json.dumps(dict(prompt=f'Example {i}',seed=233+i,sample_id=f'p{i}')) for i in range(200)))
        self.video=self.root/'video.jsonl'
        (self.root/'example.png').write_bytes(b'synthetic path validation only')
        self.video.write_text('\n'.join(json.dumps(dict(image='example.png',seed=233+i,sample_id=f'v{i}')) for i in range(200)))
    def tearDown(self):self.temp.cleanup()
    def call(self,*args,check=True):
        return subprocess.run([sys.executable,str(ROOT/'run.py'),*args,'--model-dir',str(self.root/'model'),'--output',str(self.root/'out'),'--dry-run'],cwd=ROOT,capture_output=True,text=True,check=check)
    def test_all_five_training_default_count(self):
        for model in ('sdxl','svd','pixart','sana','sd3'):
            for world in (4,8):
                q=json.loads(self.call('train','--model',model,'--data',str(self.video if model=='svd' else self.data),'--world',str(world)).stdout)
                self.assertEqual(q['validated_samples'],200);self.assertEqual(q['steps'],25 if model=='svd' else 20)
                self.assertTrue(Path(q['command'][2]).is_file())
    def test_sync_requires_no_beta(self):
        for model in ('sdxl','svd','pixart','sana','sd3'):
            q=json.loads(self.call('infer','--model',model,'--method','sync','--world','4','--data',str(self.video if model=='svd' else self.data),'--samples','2').stdout)
            self.assertEqual(q['validated_samples'],2)
            self.assertNotIn('--pair-artifact-dir',q['command'])
    def test_unet_distrifusion_requires_no_beta(self):
        for model in ('sdxl','svd'):
            for world in (4,8):
                q=json.loads(self.call('infer','--model',model,'--method','distrifusion','--world',str(world),'--data',str(self.video if model=='svd' else self.data),'--samples','2').stdout)
                self.assertEqual(q['validated_samples'],2)
                self.assertEqual(q['command'][q['command'].index('--method')+1],'distrifusion')
                self.assertNotIn('--pair-artifact-dir',q['command'])
    def test_otil_config_for_all_models(self):
        for model in ('sdxl','svd','sd3','pixart','sana'):
            for world in (4,8):
                data=self.video if model=='svd' else self.data
                opts=['--fraction','0.5','--otil-prefix','2','--otil-refresh','3']
                if model in ('sdxl','svd','sd3'):opts+=['--otil-tile-size','4']
                q=json.loads(self.call('infer','--model',model,'--world',str(world),'--method','otil','--data',str(data),'--samples','2',*opts).stdout)
                cmd=q['command']
                def arg(key):return cmd[cmd.index(key)+1]
                self.assertEqual(arg('--method'),'otil')
                self.assertEqual(arg('--fraction'),'0.5')
                self.assertEqual(arg('--otil-refresh'),'3')
                self.assertEqual(arg('--sync-warmup' if model in ('sdxl','svd') else '--otil-prefix'),'1' if model in ('sdxl','svd') else '2')
                if model in ('sdxl','svd','sd3'):self.assertEqual(arg('--otil-tile-size'),'4')
                self.assertNotIn('--pair-artifact-dir',cmd)
                self.assertNotIn('--policy',cmd)
        q=json.loads(self.call('infer','--model','sd3','--method','otil','--world','8','--data',str(self.data),'--steps','28','--samples','2').stdout)
        self.assertEqual(q['steps'],28)
    def test_otil_invalid_options(self):
        for model,options in [('sd3',['--otil-tile-size','3']),('sd3',['--fraction','0']),('sdxl',['--otil-prefix','0']),('sdxl',['--otil-refresh','-1']),('pixart',['--otil-tile-size','4']),('sana',['--beta','beta.json'])]:
            result=self.call('infer','--model',model,'--method','otil','--world','4','--data',str(self.data),'--samples','1',*options,check=False)
            self.assertNotEqual(result.returncode,0)
    def test_native_and_pipefusion(self):
        for model in ('sdxl','svd','pixart','sana','sd3'):
            q=json.loads(self.call('infer','--model',model,'--method','native','--world','1','--data',str(self.video if model=='svd' else self.data),'--samples','1').stdout)
            self.assertEqual(q['world'],1)
        for model in ('pixart','sana','sd3'):
            self.call('infer','--model',model,'--method','pipefusion','--world','8','--data',str(self.data),'--samples','1')
    def test_short_manifest_is_error(self):
        with self.assertRaises(ValueError):choose_rows(self.data,201)
        self.assertEqual(read_manifest(self.video,video=True)[0]['image'],str((self.root/'example.png').resolve()))
        self.data.write_text('{"prompt":"x","sample_id":"../bad"}\n')
        with self.assertRaises(ValueError):read_manifest(self.data)
    def make_beta(self,model,world=4):
        p=world//2;layers={'sd3':24,'pixart':28,'sana':20}[model];t=20
        b=[[[[[(1 if i==0 or d==s else .2+(i+l)%5/10) for s in range(p)] for d in range(p)] for c in range(2)] for l in range(layers)] for i in range(t)]
        return dict(model=model,training_complete=True,training_mode='train',not_proxy=True,base_weights_frozen=True,completed_samples=7,requested_samples=7,world=world,shape=[t,layers,2,p,p],beta=b)
    def test_learned_dit_policies(self):
        for model in ('sd3','pixart','sana'):
            for world in (4,8):
                export=self.make_beta(model,world)
                for kind,method in [('spatial','memento'),('pipeline','pipe_memento')]:
                    result=derive(export,model,kind,fraction=.15,pipe_steps=2)
                    self.assertEqual(result['training_samples'],7)
                    policy=self.root/'policy.json';policy.write_text(json.dumps(result))
                    self.call('infer','--model',model,'--method',method,'--world',str(world),'--data',str(self.data),'--samples','2','--policy',str(policy))
                    if kind=='spatial':
                        expected=round(.15*20*export['shape'][1]);self.assertEqual(len(result['reuse']),expected)
                    else:self.assertEqual(len(result['reuse_steps']),2)
        export['not_proxy']=False
        with self.assertRaises(ValueError):derive(export,'sana','spatial')
    def test_unet_learned_beta_and_shape(self):
        for model,t,l,h,w in [('sdxl',20,70,1024,1024),('svd',25,16,576,1024)]:
            for spatial in (2,4):
                p=self.root/'beta';p.mkdir(exist_ok=True)
                training=dict(model=model,steps=t,height=h,width=w,samples=7,epochs=1,frames=14,svd_min_guidance=1,svd_max_guidance=3,fps=7,motion_bucket_id=127,noise_aug_strength=.02)
                b=[[[[[1 if i==0 or d==s else .3 for s in range(spatial)] for d in range(spatial)] for c in range(2)] for lidx in range(l)] for i in range(t)]
                export=dict(axes=['step','layer','cfg_branch','destination_spatial_rank','source_spatial_rank'],metadata=dict(training=training,layout=f'cfg2_spatial{spatial}_attention_only',cfg_branches=['unconditional','conditional'],scheduler='EulerDiscreteScheduler',score_definition='fresh KV coefficient; reuse_score=1-beta; local diagonal fixed fresh',layers=[f'layer{i}' for i in range(l)],timesteps=list(reversed(range(t))),control_only=False),beta=b)
                (p/'beta_pair.json').write_text(json.dumps(export))
                (p/'summary.json').write_text(json.dumps(dict(completed_samples=7,control_only=False,base_weights_frozen=True,beta_shape=[t,l,2,spatial,spatial])))
                q=PairPolicy(p,spatial,.6,10,0,model=model)
                self.assertTrue(q.refresh(0,0,0,0,1));self.assertFalse(q.refresh(3,0,0,0,1));self.assertTrue(q.refresh(3,0,0,0,0))
                self.call('infer','--model',model,'--method','memento','--world',str(spatial*2),'--data',str(self.video if model=='svd' else self.data),'--beta',str(p),'--samples','2')
                with self.assertRaises(ValueError):PairPolicy(p,4 if spatial==2 else 2,model=model)
    def test_bundled_200_sample_betas(self):
        ckpt=ROOT/'checkpoints'
        self.assertEqual({p.name for p in ckpt.iterdir() if p.is_dir()},{'sdxl','sana'})
        for world in (4,8):
            d=ckpt/'sdxl'/f'w{world}'
            policy=PairPolicy(d,world//2,model='sdxl')
            self.assertEqual(policy.provenance['completed_samples'],200)
            self.call('infer','--model','sdxl','--method','memento','--world',str(world),'--data',str(self.data),'--beta',str(d),'--samples','1')
            d=ckpt/'sana'/f'w{world}'
            export=json.loads((d/'beta.json').read_text())
            summary=json.loads((d/'summary.json').read_text())
            self.assertEqual(summary['status'],'PASS')
            self.assertEqual(summary['samples'],200)
            for kind,method in [('spatial','memento'),('pipeline','pipe_memento')]:
                result=derive(export,'sana',kind,fraction=.15,pipe_steps=2)
                self.assertEqual(result['training_samples'],200)
                self.assertEqual(result['world'],world)
                plan=self.root/f'sana-{world}-{kind}.json'
                plan.write_text(json.dumps(result))
                self.call('infer','--model','sana','--method',method,'--world',str(world),'--data',str(self.data),'--samples','1','--policy',str(plan))
    def test_python_syntax(self):
        for f in ROOT.rglob('*.py'):
            if '.git' not in f.parts:compile(f.read_bytes(),str(f),'exec')
if __name__=='__main__':unittest.main()
