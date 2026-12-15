"""Generate a fixed-structure ML Jacobian fill for finite RMS inputs."""
import numpy as np
from numba import njit


@njit(inline='never')
def fill_higher_degree(values, factors, coefficients, offsets, derivatives):
    for term in range(len(offsets) - 1):
        start, stop = offsets[term:term + 2]
        product, zero_count = 1.0, 0
        for i in range(start, stop):
            factor = coefficients[i] * values[factors[i]] + (1.0 - abs(coefficients[i]))
            product *= factor
            zero_count += abs(factor) <= 1e-12
        for i in range(start, stop):
            coefficient = coefficients[i]
            factor = coefficient * values[factors[i]] + (1.0 - abs(coefficient))
            if abs(factor) > 1e-12:
                derivatives[i] = coefficient * product / factor
            elif zero_count == 1:
                remainder = 1.0
                for j in range(start, stop):
                    if j != i:
                        remainder *= coefficients[j] * values[factors[j]] + (1.0 - abs(coefficients[j]))
                derivatives[i] = coefficient * remainder
            else:
                derivatives[i] = 0.0


def build_specialized_fill(structure, plan, batch_size=64):
    """Emit fixed input and output indices, keeping Phi weights mutable."""
    derivative_expr = {}
    assignments = []
    high_inputs, high_coefficients, high_offsets = [], [], [0]
    degree_counts = {}
    for start, stop in zip(structure.indptr[:-1], structure.indptr[1:]):
        degree = int(stop - start)
        degree_counts[degree] = degree_counts.get(degree, 0) + 1
        if degree == 0:
            continue
        coefficients = [float(v) for v in structure.data[start:stop]]
        inputs = [int(v) for v in structure.indices[start:stop]]
        if degree == 1:
            derivative_expr[start] = repr(coefficients[0])
        elif degree == 2:
            a, b = coefficients
            i, j = inputs
            left = f'({a!r} * x[{i}] + {1.0 - abs(a)!r})'
            right = f'({b!r} * x[{j}] + {1.0 - abs(b)!r})'
            assignments.append(
                f'    a, b = {left}, {right}\n'
                f'    if abs(a) <= 1e-12 and abs(b) <= 1e-12:\n'
                f'        work[{start}], work[{start+1}] = 0.0, 0.0\n'
                f'    else:\n'
                f'        work[{start}], work[{start+1}] = {a!r} * b, {b!r} * a'
            )
            derivative_expr[start] = f'work[{start}]'
            derivative_expr[start + 1] = f'work[{start+1}]'
        else:
            first = len(high_inputs)
            high_inputs.extend(inputs)
            high_coefficients.extend(coefficients)
            high_offsets.append(len(high_inputs))
            for offset in range(degree):
                derivative_expr[start + offset] = f'high_work[{first + offset}]'
    contributions = [[] for _ in range(plan.jacobian.nnz)]
    for k, (target, factor) in enumerate(zip(plan.targets, plan.factors)):
        contributions[target].append(f'w[{k}] * {derivative_expr[factor]}')
    outputs = [
        f'    out[{target}] = ' + ' + '.join(['0.0', *terms])
        for target, terms in enumerate(contributions)
    ]

    namespace = {'fill_higher_degree': fill_higher_degree,
                 'high_inputs': np.array(high_inputs, dtype=np.intp),
                 'high_coefficients': np.array(high_coefficients, dtype=float),
                 'high_offsets': np.array(high_offsets, dtype=np.intp)}
    calls = []
    if high_inputs:
        calls.append('    fill_higher_degree(x, high_inputs, high_coefficients, high_offsets, high_work)')
    batch_count = 0
    for lines in (assignments, outputs):
        for start in range(0, len(lines), batch_size):
            name = f'fill_batch_{batch_count}'
            exec(f'def {name}(x, w, work, high_work, out):\n' +
                 '\n'.join(lines[start:start + batch_size]), namespace)
            namespace[name] = njit(error_model='numpy')(namespace[name])
            calls.append(f'    {name}(x, w, work, high_work, out)')
            batch_count += 1
    exec('def fill(x, w, work, high_work, out):\n' + '\n'.join(calls), namespace)
    return (njit(error_model='numpy')(namespace['fill']),
            np.empty(structure.nnz), np.empty(len(high_inputs)), degree_counts, batch_count)
