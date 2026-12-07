"""Exact calculations for the 2021 common midterm and final, plus editable examples."""
from pathlib import Path
import json
import sympy as S

M=S.Matrix
def plain(v):
    if isinstance(v,S.MatrixBase):return [[str(x) for x in row] for row in v.tolist()]
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    if isinstance(v,S.Basic):return str(v)
    return v

def references():
    t,c=S.symbols('t c')
    out={}
    a=M.ones(5);a+=S.diag(0,1,1,1,1)
    upper=a.copy()
    for i in range(1,5):upper[i,:]=upper[i,:]-upper[0,:]
    out['M01']={'A':a,'row_reduced':upper,'determinant':a.det()}
    p=M([[1,-1],[1,-1]]);a=M([[1,0,0],[0,0,1]]);y=M([1,0,1])
    out['M05']={'P':p,'A':a,'y':y,'Ay':a*y,'PAy':p*a*y,
                'null_A':a.nullspace(),'null_PA':(p*a).nullspace()}
    q=S.diag(1,-1);x=M([1,-1]);a=M([[1,-1]]*3);b=M.ones(3,2)
    out['M06']={'Q':q,'x':x,'first_A':a,'first_Ax':a*x,'first_AQx':a*q*x,
                'second_A':b,'second_Ax':b*x,'second_AQx':b*q*x}
    a=M([[3,3],[2,-1],[1,1]])
    out['M07']={'A':a,'rref':a.rref()[0],'rank':a.rank(),'nullity':2-a.rank()}
    candidates=[M([[-1,1,0],[-2,2,0],[1,-1,0]]),
                M([[1,1,-2],[2,2,-4],[1,-1,-2]]),
                M([[1,1,-2],[0,2,-2],[0,-1,1]]),
                M([[-1,1,0],[0,2,-2],[0,-1,1]])]
    out['M08']={'candidates':[{'matrix':a,'Ae2':a*M([0,1,0]),
             'Aones':a*M([1,1,1]),'rank':a.rank()} for a in candidates],
             'source_solution_b_last_entry':2,
             'question_b_last_entry':-2}
    a=M([[1,-1,2],[-1,c,2],[3,-3,c]])
    out['M09']={'A':a,'determinant':S.expand(a.det()),'factored':S.factor(a.det()),
                'roots':S.solve(a.det(),c),
                'nullspaces_at_roots':{str(z):a.subs(c,z).nullspace() for z in [1,6]}}
    u=M([[1,1,1,1],[0,1,1,1],[0,0,1,1],[0,0,0,1]])
    out['M10h']={'cumulative_coefficient_matrix':u,'inverse':u.inv(),'determinant':u.det()}
    a=M([[1,1,-1],[0,3,0],[0,1,2]]);b=M([[2,0,2,1],[1,1,1,2],[0,1,0,0]])
    reduced=a.row_join(b).rref()[0];solution=reduced[:,3:]
    out['M11']={'A':a,'B':b,'augmented_rref':reduced,'solution':solution,'residual':a*solution-b}
    a=M([[2,-3,4,2,0],[1,-1,2,2,1],[0,0,0,4,4],[-2,1,-4,2,4]])
    b=M([1,2,4,1]);x0=M([1,1,0,1,0]);v1=M([-2,0,1,0,0]);v2=M([1,0,0,-1,1])
    bp=S.pi*a[:,2]+S.sqrt(2)*a[:,1]+2021*a[:,4]
    xp=M([0,S.sqrt(2),S.pi,0,2021])
    out['M12']={'A':a,'b':b,'augmented_rref':a.row_join(b).rref()[0],
                'particular':x0,'null_basis':[v1,v2],'Ax0_minus_b':a*x0-b,
                'Av1':a*v1,'Av2':a*v2,'bprime':bp,'one_xprime':xp,'Axprime_minus_bprime':a*xp-bp}
    z=M.zeros(2);n=M([[0,1],[0,0]])
    out['F01a']={'zero_charpoly':(z-t*S.eye(2)).det(),'nilpotent_charpoly':(n-t*S.eye(2)).det(),'ranks':[z.rank(),n.rank()]}
    v=M([0,1,2,3,4]);w=M.ones(5,1);proj=S.eye(5)-w*w.T/(w.dot(w))
    C=M([[1,1,1,1],[-1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,-1]])
    out['F02']={'v':v,'w':w,'projection_matrix':proj,'projection':proj*v,
                'C':C,'Gram':C.T*C,'Gram_inverse':(C.T*C).inv(),
                'basis_projection':C*(C.T*C).inv()*C.T*v,
                'normal_residual':v-proj*v}
    a=M([[0,0,0,0,2],[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0]])
    out['F03']={'example_companion_matrix':a,'determinant':a.det(),'trace':S.trace(a),
                'charpoly_A_minus_tI':S.expand((a-t*S.eye(5)).det()),
                'charpoly_A2_minus_tI':S.expand((a*a-t*S.eye(5)).det())}
    a=M([[-5,6,1],[-1,2,1],[-8,6,4]]);b=(a*a+2*a).T
    out['F04']={'A':a,'eigenvalues':a.eigenvals(),'B':b,'B_eigenvalues':b.eigenvals(),'left_eigenvalues':a.T.eigenvals(),
                'lambda_minus4_calculation':S.Integer(-4)**2+2*S.Integer(-4)}
    e=M([[1,1,1],[0,1,-1],[-1,1,1]])
    out['F05']={'derivative_evaluation_matrix_at_zero':e,'determinant':e.det(),'nullspace':e.nullspace()}
    a=M([[1,2],[3,4]]);b=(a+a.T)/2;r=a-b
    out['F06']={'A':a,'closest_symmetric':b,'residual':r,'squared_Frobenius_error':S.trace(r.T*r)}
    k=S.symbols('k',real=True);a=M([[0,-k],[k,0]]);q=(S.eye(2)-a).inv()*(S.eye(2)+a)
    out['F07']={'A':a,'Q':S.simplify(q),'QQT':S.simplify(q*q.T),'det_I_minus_A':(S.eye(2)-a).det(),
                'commutator':(S.eye(2)+a)*(S.eye(2)-a)-(S.eye(2)-a)*(S.eye(2)+a)}
    x=S.symbols('x',real=True);p=1+x*x
    full=S.integrate(p*p,(x,-2,2))/2;diagonal=S.integrate(1+x**4,(x,-2,2))/2
    out['F08']={'counterexample_polynomial':p,'complete_integral':full,
                'source_diagonal_only_expression':diagonal,'missing_cross_term':full-diagonal,
                'constant_under_k_weight':0,'constant_under_kplus1_weight':1}
    a0,a1,a2,a3=S.symbols('a0 a1 a2 a3')
    out['F09']={'polynomial':a0+a1*x+a2*x*x+a3*x**3,'image_matrix':M([[a0,a1],[a2,a3]]),'dimensions':[4,4]}
    C=M([[1,1],[1,2],[1,3],[1,4]]);y=M([0,1,2,4]);beta=(C.T*C).inv()*C.T*y;fit=C*beta;r=y-fit
    perp=M([[1,2],[-2,-3],[1,0],[0,1]])
    out['F10']={'C':C,'y':y,'Gram':C.T*C,'CTy':C.T*y,'beta_b_a':beta,
                'fitted':fit,'residual':r,'squared_error':r.dot(r),'CT_residual':C.T*r,
                'perp_basis':perp,'CT_perp':C.T*perp,'perp_rank':perp.rank()}
    return plain(out)

def editable(cfg):
    n=cfg['det_size'];a=M.ones(n)+S.diag(*([0]+[1]*(n-1)))
    v=M(cfg['project_vector']);w=M.ones(len(v),1);z=v-w*(w.dot(v)/w.dot(w))
    a2=M(cfg['symmetric_input']);sym=(a2+a2.T)/2
    k=S.Rational(str(cfg['cayley_k']));skew=M([[0,-k],[k,0]]);q=(S.eye(2)-skew).inv()*(S.eye(2)+skew)
    x=S.symbols('x');coef=[S.Rational(str(c)) for c in cfg['polynomial_coefficients']]
    p=sum(c*x**i for i,c in enumerate(coef));diag=sum(c*c*x**(2*i) for i,c in enumerate(coef))
    C=M([[1,S.Rational(str(row[0]))] for row in cfg['points']]);y=M([S.Rational(str(row[1])) for row in cfg['points']])
    b=(C.T*C).inv()*C.T*y;fit=C*b;r=y-fit
    return plain({'input':cfg,'determinant':a.det(),'det_matrix':a,
      'hyperplane_projection':z,'removed_mean':w.dot(v)/w.dot(w),'projection_sum':sum(z),
      'closest_symmetric':sym,'symmetric_residual':a2-sym,
      'symmetric_squared_error':S.trace((a2-sym).T*(a2-sym)),
      'cayley_Q':q,'cayley_QQT':q*q.T,
      'polynomial':p,'integral_full':S.integrate(p*p,(x,-2,2))/2,
      'integral_diagonal_only':S.integrate(diag,(x,-2,2))/2,
      'coefficient_norm_squared':sum(c*c for c in coef),
      'k_weighted_norm_squared':sum(i*c*c for i,c in enumerate(coef)),
      'kplus1_weighted_norm_squared':sum((i+1)*c*c for i,c in enumerate(coef)),
      'regression_Gram':C.T*C,'regression_b_a':b,'regression_fitted':fit,
      'regression_residual':r,'regression_squared_error':r.dot(r),'regression_normal_residual':C.T*r})

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('output');a=ap.parse_args()
    cfg=json.loads(Path(a.input).read_text(encoding='utf-8'))
    out={'references':references(),'editable':editable(cfg)}
    Path(a.output).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':a.output,'reference_groups':len(out['references']),'editable':out['editable']},ensure_ascii=False))
