"""Exact, editable calculations accompanying the two official Span uploads.

Run: python span_redundancy.py config-default.json results-default.json
Every displayed number is stored as an exact Fraction string.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import sys


def vector(values):
    return [F(str(v)) for v in values]


def combine(columns, coefficients):
    return [sum((c * u[i] for c, u in zip(coefficients, columns)), F(0))
            for i in range(len(columns[0]))]


def encode(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [encode(v) for v in value]
    return value


def rank(columns):
    rows = [list(row) for row in zip(*columns)]
    pivot = 0
    for j in range(len(columns)):
        pick = next((i for i in range(pivot, len(rows)) if rows[i][j]), None)
        if pick is None:
            continue
        rows[pivot], rows[pick] = rows[pick], rows[pivot]
        divisor = rows[pivot][j]
        rows[pivot] = [v / divisor for v in rows[pivot]]
        for i in range(len(rows)):
            if i != pivot:
                multiplier = rows[i][j]
                rows[i] = [a - multiplier * b for a, b in zip(rows[i], rows[pivot])]
        pivot += 1
        if pivot == len(rows):
            break
    return pivot


def calculate(config):
    a, b, c, d = map(vector, ([1, -1], [-2, 2], [2, 1], [-1, 3]))
    target = vector(config['original_target'])
    p, q = target
    times = vector(config['family_parameters'])
    alpha, gamma = (p - 2*q)/3, (p + q)/3
    original_family = []
    for t in times:
        coefficients = [alpha + 2*t, t, gamma]
        original_family.append({'t': t, 'coefficients': coefficients,
            'individual_terms': [[x*y for y in u] for x, u in zip(coefficients, [a,b,c])],
            'output': combine([a,b,c], coefficients)})
    s3 = {'columns': [a,b,c], 'target': target, 'base_coefficients': [alpha,F(0),gamma],
          'null_direction': [F(2),F(1),F(0)], 'rank': rank([a,b,c]),
          'family': original_family}

    inp = config['replacement_example']
    u1, u2 = vector(inp['u1']), vector(inp['u2'])
    recipe = vector(inp['recipe'])
    v = combine([u1,u2], recipe)
    coefficients = vector(inp['coefficients'])
    c1, c2, cv = coefficients
    absorbed = [c1+cv*recipe[0], c2+cv*recipe[1]]
    replacement_target = combine([u1,u2,v], coefficients)
    replacement_family = []
    for t in times:
        cf = [absorbed[0]-recipe[0]*t, absorbed[1]-recipe[1]*t, t]
        replacement_family.append({'t':t, 'coefficients':cf,
                                   'output':combine([u1,u2,v],cf)})
    replacement = {'u1':u1,'u2':u2,'recipe':recipe,'v':v,
        'original_coefficients':coefficients,
        'individual_terms':[[x*y for y in u] for x,u in zip(coefficients,[u1,u2,v])],
        'target':replacement_target,'absorbed_coefficients':absorbed,
        'absorbed_terms':[[x*y for y in u] for x,u in zip(absorbed,[u1,u2])],
        'absorbed_output':combine([u1,u2],absorbed),
        'append_zero_coefficients':absorbed+[F(0)],
        'zero_relation_coefficients':recipe+[F(-1)],
        'zero_relation_output':combine([u1,u2,v],recipe+[F(-1)]),
        'basis_rank':rank([u1,u2]),'family_is_complete':rank([u1,u2])==2,
        'family':replacement_family}

    keep_ac = [alpha,gamma]
    keep_bc = [-alpha/2,gamma]
    keep_c_scalar = q
    deletions = {'target':target,'keep_a_c':{'coefficients':keep_ac,'output':combine([a,c],keep_ac),'rank':rank([a,c])},
        'keep_b_c':{'coefficients':keep_bc,'output':combine([b,c],keep_bc),'rank':rank([b,c])},
        'keep_c':{'coefficient_for_second_coordinate':keep_c_scalar,
                  'resulting_vector':combine([c],[keep_c_scalar]),
                  'target_is_reachable':p==2*q,'rank':rank([c])},
        'general_coefficients_ac':['(p-2q)/3','(p+q)/3'],
        'general_coefficients_bc':['-(p-2q)/6','(p+q)/3']}

    ccoef, dcoef = (3*p+q)/7, (2*q-p)/7
    s4 = {'columns':[a,b,c,d],'target':target,
        'a_from_c_d':[F(2,7),F(-3,7)],'b_from_c_d':[F(-4,7),F(6,7)],
        'a_reconstructed':combine([c,d],[F(2,7),F(-3,7)]),
        'b_reconstructed':combine([c,d],[F(-4,7),F(6,7)]),
        'd_from_a_c':[F(-7,3),F(2,3)],
        'd_reconstructed':combine([a,c],[F(-7,3),F(2,3)]),
        'remaining_rank':rank([c,d]),'target_coefficients_c_d':[ccoef,dcoef],
        'individual_terms':[[ccoef*x for x in c],[dcoef*x for x in d]],
        'output':combine([c,d],[ccoef,dcoef]),
        'general_coefficients_cd':['(3p+q)/7','(2q-p)/7']}
    return encode({'inputs':config,'original_s3_family':s3,
                   'coefficient_absorption':replacement,
                   'remove_one_or_both_s3':deletions,'remove_two_with_s4':s4})


def main():
    config_path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('config-default.json')
    output = Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).with_name('results-default.json')
    result = calculate(json.loads(config_path.read_text(encoding='utf-8')))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
