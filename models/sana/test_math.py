"""Small algebra/gradient tests, independent of model and GPU."""
import torch
from torch.nn import functional as F
from linear_transport import sufficient,evaluate,mix


def main():
    torch.manual_seed(7)
    for spatial in [2,4]:
        q,k,v=[torch.randn(1,3,16,4,dtype=torch.float64) for _ in range(3)]
        # Processor intentionally accumulates stats in FP32, same as Native.
        full=evaluate(q,sufficient(k,v))
        stats=torch.stack([sufficient(a,b) for a,b in zip(k.chunk(spatial,2),v.chunk(spatial,2))])
        actual=evaluate(q,stats.sum(0))
        torch.testing.assert_close(full,actual,atol=2e-6,rtol=2e-6)
        beta=torch.full((spatial,),.7,requires_grad=True)
        old=stats*.8;out=evaluate(q,mix(stats,old,beta,0))
        F.mse_loss(out,full).backward()
        assert beta.grad is not None and beta.grad[0]==0 and torch.count_nonzero(beta.grad[1:])==spatial-1
        # Full-refresh gates exactly recover fresh statistics.
        torch.testing.assert_close(mix(stats,old,torch.ones(spatial),0),sum(stats),atol=0,rtol=0)
    print('LINEAR_ATTENTION_ALGEBRA_AND_DATA_GRADIENT_PASS')


if __name__=='__main__':main()
