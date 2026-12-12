"""Multiply, square and reduce for NVIDIA cards as PTX on 32-bit limbs: one widening multiply
(32 x 32 -> 64 bits) per limb pair, summed with add-with-carry chains. Measured on an RTX 5060 Ti,
squaring modulo 2^256 - 189: 37 G/s this way, 34 G/s with mad/madc chains, 26 G/s with 64-bit limbs
through 128-bit integers.

The instruction lists are generated here, run through a small model of the PTX semantics against
Python integers (`python3 gen_madc.py test`), and written out as inline-assembly C functions for
kernels/bc3.cu (make_cuda.py includes them and runs the test on every build)."""
import random, sys

M32 = (1 << 32) - 1

def wide(o, k, a, b):
    """l<k>, g<k> = low and high half of a * b"""
    o.append(('mul.wide', 'p', a, b)); o.append(('lo', 'l%d' % k, 'p')); o.append(('hi', 'g%d' % k, 'p'))

def acc_row(o, prods, pos0):
    """add the products (a, b), which sit at consecutive limbs pos0.., into t; limb pos0 + len is still zero"""
    k = len(prods)
    for m, (a, b) in enumerate(prods): wide(o, m, a, b)
    for m in range(k): o.append((('add.cc' if m == 0 else 'addc.cc'), 't%d' % (pos0 + m), 't%d' % (pos0 + m), 'l%d' % m))
    o.append(('addc', 't%d' % (pos0 + k), '0', '0'))
    for m in range(k):
        o.append((('add' if m == 0 else 'addc') + ('' if m == k - 1 else '.cc'), 't%d' % (pos0 + m + 1), 't%d' % (pos0 + m + 1), 'g%d' % m))

def mul_ops(n=8):
    """t[0..2n-1] = a[0..n-1] * b[0..n-1]"""
    o = [('mov', 't%d' % i, '0') for i in range(2 * n)]
    for j in range(n): acc_row(o, [('a%d' % i, 'b%d' % j) for i in range(n)], j)
    return o

def sqr_ops(n=8):
    """t[0..2n-1] = a[0..n-1]^2: the cross products once, doubled, plus the squares"""
    o = [('mov', 't%d' % i, '0') for i in range(2 * n)]
    for i in range(n - 1): acc_row(o, [('a%d' % i, 'a%d' % j) for j in range(i + 1, n)], 2 * i + 1)
    o.append(('add.cc', 't1', 't1', 't1'))
    for k in range(2, 2 * n - 1): o.append(('addc.cc', 't%d' % k, 't%d' % k, 't%d' % k))
    o.append(('addc', 't%d' % (2 * n - 1), '0', '0'))
    for i in range(n): wide(o, i, 'a%d' % i, 'a%d' % i)
    o.append(('mov', 't0', 'l0'))
    o.append(('add.cc', 't1', 't1', 'g0'))
    for i in range(1, n):
        o.append(('addc.cc', 't%d' % (2 * i), 't%d' % (2 * i), 'l%d' % i))
        o.append(('addc' + ('' if i == n - 1 else '.cc'), 't%d' % (2 * i + 1), 't%d' % (2 * i + 1), 'g%d' % i))
    return o

def fold_head(o, n):
    """r += h * c; what spills over 2^(32n) is left in x (at most c)"""
    for i in range(n): wide(o, i, 'h%d' % i, 'c')
    for i in range(n): o.append((('add.cc' if i == 0 else 'addc.cc'), 'r%d' % i, 'r%d' % i, 'l%d' % i))
    o.append(('addc', 'x', '0', '0'))
    for i in range(n - 1): o.append((('add.cc' if i == 0 else 'addc.cc'), 'r%d' % (i + 1), 'r%d' % (i + 1), 'g%d' % i))
    o.append(('addc', 'x', 'x', 'g%d' % (n - 1)))

def red_ops(n=8):
    """r[0..n-1] = r + h * 2^(32n), folded modulo 2^(32n) - c: congruent and below 2^(32n) (not always below the modulus)"""
    o = []
    fold_head(o, n)
    # x times 2^(32n) folds to x * c, below 2^64
    wide(o, 0, 'x', 'c')
    o.append(('add.cc', 'r0', 'r0', 'l0')); o.append(('addc.cc', 'r1', 'r1', 'g0'))
    for i in range(2, n): o.append(('addc.cc', 'r%d' % i, 'r%d' % i, '0'))
    o.append(('addc', 'y', '0', '0'))
    # a last carry (y is 0 or 1) folds to c; the sum is then small and cannot carry again
    o.append(('mul.lo', 'l0', 'y', 'c'))
    o.append(('add.cc', 'r0', 'r0', 'l0'))
    for i in range(1, n): o.append(('addc' + ('' if i == n - 1 else '.cc'), 'r%d' % i, 'r%d' % i, '0'))
    return o

def red_secp_ops():
    """the same for the secp256k1 field, 2^256 - 2^32 - 977: h * 2^256 folds to h * 977 + (h << 32); c is 977"""
    o = []
    fold_head(o, 8)
    o.append(('add.cc', 'r1', 'r1', 'h0'))
    for i in range(1, 7): o.append(('addc.cc', 'r%d' % (i + 1), 'r%d' % (i + 1), 'h%d' % i))
    o.append(('addc.cc', 'x', 'x', 'h7'))
    o.append(('addc', 'y', '0', '0'))
    # what is left above 2^256 is x + y * 2^32; times 2^32 + 977 that is
    # x * 977 + (x + y * 977) * 2^32 + y * 2^64
    wide(o, 0, 'x', 'c')
    o.append(('add.cc', 'r0', 'r0', 'l0')); o.append(('addc.cc', 'r1', 'r1', 'g0'))
    for i in range(2, 8): o.append(('addc.cc', 'r%d' % i, 'r%d' % i, '0'))
    o.append(('addc', 'z', '0', '0'))
    o.append(('add.cc', 'r1', 'r1', 'x'))
    o.append(('addc.cc', 'r2', 'r2', 'y'))
    for i in range(3, 8): o.append(('addc.cc', 'r%d' % i, 'r%d' % i, '0'))
    o.append(('addc', 'z', 'z', '0'))
    o.append(('mul.lo', 'l0', 'y', 'c'))
    o.append(('add.cc', 'r1', 'r1', 'l0'))
    for i in range(2, 8): o.append(('addc.cc', 'r%d' % i, 'r%d' % i, '0'))
    o.append(('addc', 'z', 'z', '0'))
    # a last carry (z is 0 or 1) folds to 2^32 + 977; the sum is then small and cannot carry again
    o.append(('mul.lo', 'l0', 'z', 'c'))
    o.append(('add.cc', 'r0', 'r0', 'l0'))
    o.append(('addc.cc', 'r1', 'r1', 'z'))
    for i in range(2, 8): o.append(('addc' + ('' if i == 7 else '.cc'), 'r%d' % i, 'r%d' % i, '0'))
    return o

def run(ops, env):
    """the PTX semantics of the instructions used above; a sum that overflows without .cc is an error"""
    cf = 0
    v = lambda s: 0 if s == '0' else env[s]
    for op in ops:
        name, d = op[0], op[1]
        if name == 'mov': env[d] = v(op[2]); continue
        if name == 'mul.wide': env[d] = v(op[2]) * v(op[3]); continue
        if name == 'lo': env[d] = env[op[2]] & M32; continue
        if name == 'hi': env[d] = env[op[2]] >> 32; continue
        if name == 'mul.lo': env[d] = (v(op[2]) * v(op[3])) & M32; continue
        cc = name.endswith('.cc')
        base = name.split('.')[0]
        s = v(op[2]) + v(op[3]) + (cf if base == 'addc' else 0)
        if not cc and s > M32: raise AssertionError('carry lost at %r' % (op,))
        env[d] = s & M32
        if cc: cf = s >> 32
    return env

def test(n=20000):
    rnd = random.Random(7)
    for nl, consts in ((8, (189, 36113, 977, M32, 1)), (4, (159, 15449, M32, 1)), (2, (59, 1469, M32, 1))):
        bits = 32 * nl
        top = 1 << bits
        edge = [0, 1, top - 1, top - 189, top - consts[0], top - consts[1], top >> 1, M32, top - (1 << 32), (top - 1) ^ (M32 << (bits // 2 - 32))]
        if nl == 8: edge += [top - (1 << 32) - 977, top - (1 << 32) - 978]
        def pick(): return rnd.choice(edge) if rnd.random() < 0.25 else rnd.getrandbits(bits) >> rnd.choice([0, 0, 0, 31, bits // 4, bits - 56])
        mo, so, ro, rs = mul_ops(nl), sqr_ops(nl), red_ops(nl), red_secp_ops()
        val = lambda env, k, cnt: sum(env['%s%d' % (k, i)] << 32 * i for i in range(cnt))
        for _ in range(n):
            a, b = pick(), pick()
            env = {}
            for i in range(nl): env['a%d' % i] = (a >> 32 * i) & M32; env['b%d' % i] = (b >> 32 * i) & M32
            run(mo, env)
            assert val(env, 't', 2 * nl) == a * b, (hex(a), hex(b))
            env = {'a%d' % i: (a >> 32 * i) & M32 for i in range(nl)}
            run(so, env)
            assert val(env, 't', 2 * nl) == a * a, hex(a)
            for c in consts:
                env = {'c': c}
                for i in range(nl): env['r%d' % i] = (a >> 32 * i) & M32; env['h%d' % i] = (b >> 32 * i) & M32
                run(ro, env)
                assert val(env, 'r', nl) % (top - c) == (a + (b << bits)) % (top - c), (hex(a), hex(b), c)
            if nl == 8:
                env = {'c': 977}
                for i in range(8): env['r%d' % i] = (a >> 32 * i) & M32; env['h%d' % i] = (b >> 32 * i) & M32
                run(rs, env)
                P = (1 << 256) - (1 << 32) - 977
                assert env['z'] <= 1 and val(env, 'r', 8) % P == (a + (b << 256)) % P, (hex(a), hex(b))
        nm = lambda o: sum(1 for x in o if x[0].startswith('mul'))
        print('%d bits: mul %d, sqr %d, reduce %d multiplies; %d cases each agree with Python integers' % (bits, nm(mo), nm(so), nm(ro), n))

UNPACK = True   # split a 64-bit product with one "mov.b64 {lo, hi}, p" (free on the card) instead of shift and convert

def emit(ops):
    A = lambda s: s if s == '0' else '%%[%s]' % s
    lines = []
    k = 0
    while k < len(ops):
        op = ops[k]; n = op[0]
        if n == 'mov': lines.append('mov.u32 %s, %s;' % (A(op[1]), A(op[2])))
        elif n == 'mul.wide': lines.append('mul.wide.u32 %s, %s, %s;' % (A(op[1]), A(op[2]), A(op[3])))
        elif n == 'lo' and UNPACK:
            hi = ops[k + 1]
            assert hi[0] == 'hi' and hi[2] == op[2]
            # %{ and %} are literal braces in an inline-assembly template
            lines.append('mov.b64 %%{%s, %s%%}, %s;' % (A(op[1]), A(hi[1]), A(op[2])))
            k += 1
        elif n == 'lo': lines.append('cvt.u32.u64 %s, %s;' % (A(op[1]), A(op[2])))
        elif n == 'hi':
            lines.append('shr.u64 %s, %s, 32;' % (A(op[2]), A(op[2])))
            lines.append('cvt.u32.u64 %s, %s;' % (A(op[1]), A(op[2])))
        else: lines.append('%s.u32 %s;' % (n, ', '.join(A(a) for a in op[1:])))
        k += 1
    return '\n'.join('        "%s\\n\\t"' % l for l in lines)

def c_function(ops, outs, ins, scratch):
    """one inline-assembly statement; every written register is in/out or early-clobber; p is the 64-bit product"""
    cons = ['[%s] "%s"(%s)' % (r, '+r' if r in ins else '=&r', r) for r in outs]
    cons += ['[%s] "=&r"(%s)' % (r, r) for r in scratch] + ['[p] "=&l"(p)']
    icons = ['[%s] "r"(%s)' % (r, r) for r in ins if r not in outs]
    return '    asm(\n' + emit(ops) + '\n        : ' + ', '.join(cons) + '\n        : ' + ', '.join(icons) + ');\n'

def header():
    out = '// generated by tools/bc3gpu/gen_madc.py (run "python3 gen_madc.py test" to check the instruction lists)\n'
    for L in (1, 2, 4):
        n = 2 * L
        T = ['t%d' % i for i in range(2 * n)]; A = ['a%d' % i for i in range(n)]; B = ['b%d' % i for i in range(n)]
        R = ['r%d' % i for i in range(n)]; H = ['h%d' % i for i in range(n)]
        LG = ['l%d' % i for i in range(n)] + ['g%d' % i for i in range(n)]
        split = lambda v, s, off=0: ''.join('    uint %s%d = (uint)%s[%d], %s%d = (uint)(%s[%d] >> 32);\n' % (v, 2 * i, s, off + i, v, 2 * i + 1, s, off + i) for i in range(L))
        pack = lambda d, v, cnt: ''.join('    %s[%d] = (ulong)%s%d | ((ulong)%s%d << 32);\n' % (d, i, v, 2 * i, v, 2 * i + 1) for i in range(cnt))
        out += '// %d-bit numbers as %d 64-bit limbs: t[0..%d] = a * b\nDEVICE void mulw%d(ulong *t, const ulong *a, const ulong *b)\n{\n' % (64 * L, L, 2 * L - 1, L) + split('a', 'a') + split('b', 'b')
        out += '    uint ' + ', '.join(T + LG) + ';\n    ulong p;\n' + c_function(mul_ops(n), T, A + B, LG) + pack('t', 't', 2 * L) + '}\n'
        out += '// t = a^2\nDEVICE void sqrw%d(ulong *t, const ulong *a)\n{\n' % L + split('a', 'a')
        out += '    uint ' + ', '.join(T + LG) + ';\n    ulong p;\n' + c_function(sqr_ops(n), T, A, LG) + pack('t', 't', 2 * L) + '}\n'
        out += '// r = t modulo 2^%d - c: congruent and below 2^%d (m_norm finishes it); r may alias t\nDEVICE void redw%d(ulong *r, const ulong *t, uint c)\n{\n' % (64 * L, 64 * L, L)
        out += split('r', 't') + split('h', 't', L) + '    uint x, y, ' + ', '.join(LG) + ';\n    ulong p;\n' + c_function(red_ops(n), R, R + H + ['c'], ['x', 'y'] + LG) + pack('r', 'r', L) + '}\n'
        if L == 4:
            out += '// the same modulo the secp256k1 field prime 2^256 - 2^32 - 977\nDEVICE void redw4_secp(ulong *r, const ulong *t)\n{\n' + split('r', 't') + split('h', 't', 4)
            out += '    uint x, y, z, c = 977, ' + ', '.join(LG) + ';\n    ulong p;\n' + c_function(red_secp_ops(), R, R + H + ['c'], ['x', 'y', 'z'] + LG) + pack('r', 'r', 4) + '}\n'
    return out

if __name__ == '__main__':
    if sys.argv[1:] == ['test']: test()
    else: sys.stdout.write(header())
