import numpy as np

from index_build.retrospective import cost_project_target


def test_joint_projection_preserves_more_signal_than_serial_scalar_shrinkage():
    n=200;b=np.full(n,1/n);aim=np.tile([-.0005,.0005],n//2)
    d=np.r_[np.full(n//2,.0036),np.full(n//2,.0001)]
    cap=.001;root=np.zeros((1,n));h=np.ones((n,1));beta=np.ones(n)
    raw_vol=np.sqrt(252*(d@aim**2))
    shrunken=aim*cap/raw_vol
    old,_=cost_project_target(b,shrunken,b,h,beta,root,d,np.zeros(n),risk_cap=cap)
    joint,_=cost_project_target(b,aim,b,h,beta,root,d,np.zeros(n),risk_cap=cap)
    distance=lambda w:np.sum((w-b-aim)**2/b)
    assert distance(joint)<distance(old)-1e-5
    assert np.sqrt(252*(d@(joint-b)**2))<=cap+1e-7
    assert joint.min()>=0 and abs(joint.sum()-1)<1e-8
