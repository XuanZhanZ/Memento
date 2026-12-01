"""Exact-count minimum-cost beta mask with a bounded consecutive freeze age."""
import math

def plan(priority, *, budget, refresh=4, max_age=1, prefix=2, suffix=2):
    steps=len(priority);layers=len(priority[0])
    eligible={(t,l) for t in range(prefix,steps-suffix) if t%refresh for l in range(layers)}
    target=math.floor(budget*len(eligible));per_layer=[]
    for l in range(layers):
        states={(0,0):(0.,())}
        for t in range(steps):
            new={}
            for (n,age),(cost,chosen) in states.items():
                choices=[((n,0),(cost,chosen))]
                if (t,l) in eligible and age<max_age:
                    choices.append(((n+1,age+1),(cost+float(priority[t][l]),chosen+(t,))))
                for key,value in choices:
                    if key not in new or value[0]<new[key][0]:new[key]=value
            states=new
        counts={}
        for (n,_),v in states.items():
            if n not in counts or v[0]<counts[n][0]:counts[n]=v
        per_layer.append(counts)
    combined={0:(0.,())}
    for l,counts in enumerate(per_layer):
        new={}
        for n,(cost,mask) in combined.items():
            for k,(other,ts) in counts.items():
                total=n+k
                if total>target:continue
                v=(cost+other,mask+tuple((t,l) for t in ts))
                if total not in new or v[0]<new[total][0]:new[total]=v
        combined=new
    if target not in combined:raise ValueError(f'Infeasible exact budget {target} with max_age={max_age}')
    slots=set(combined[target][1]);assert len(slots)==target
    return slots

if __name__=='__main__':
    import itertools,random
    rng=random.Random(3)
    p=[[rng.random() for l in range(2)] for t in range(6)]
    for cap in [1,2]:
        e=[(t,l) for t in range(6) if t%9 for l in range(2)]
        for k in range(6):
            possible=[]
            for choice in itertools.combinations(e,k):
                s=set(choice);valid=True
                for l in range(2):
                    age=0
                    for t in range(6):
                        age=age+1 if (t,l) in s else 0
                        if age>cap:valid=False
                if valid:possible.append(sum(p[t][l] for t,l in s))
            if possible:
                s=plan(p,budget=(k+.01)/len(e),refresh=9,max_age=cap,prefix=0,suffix=0)
                assert len(s)==k and abs(sum(p[t][l] for t,l in s)-min(possible))<1e-10
    p=[[rng.random() for l in range(24)] for t in range(20)]
    for frac in [.35,.5,.65]:
        s=plan(p,budget=frac)
        assert len(s)==int(288*frac)
        assert all((t-1,l) not in s for t,l in s)
    print('AGE_BOUNDED_DP_BRUTE_FORCE_AND_EXACT_BUDGET_PASS')
