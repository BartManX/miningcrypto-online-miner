"""Multiply and square modulo 2^256 - c with even/odd multiply-add-with-carry chains (PTX mad.lo.cc /
madc.hi.cc). ptxas fuses each lo/hi pair into one IMAD.WIDE.U32.X that adds the 64-bit product into
two accumulator words with the carry in and out, so the products need almost no separate additions.
Products of even- and odd-indexed limbs go to two accumulators so the lo/hi word pairs of one chain
never overlap; the odd one is added in one word up at the end.

Instruction lists are checked against Python integers (python3 gen_eo.py test)."""
import random, sys
M32 = (1 << 32) - 1

def row_chain(o, acc, start, prods, first):
    """acc[start..] += sum of prods[k] * 2^(64k) (consecutive word pairs); carry out into acc[top+1] (still 0)"""
    for k, (a, b) in enumerate(prods):
        lo = 'mad.lo.cc' if k == 0 else 'madc.lo.cc'
        o.append((lo, '%s%d' % (acc, start + 2 * k), a, b, '%s%d' % (acc, start + 2 * k)))
        o.append(('madc.hi.cc', '%s%d' % (acc, start + 2 * k + 1), a, b, '%s%d' % (acc, start + 2 * k + 1)))
    top = start + 2 * len(prods)
    # the word above the chain holds at most an earlier chain's carry (0 or 1), so this cannot overflow
    o.append(('addc', '%s%d' % (acc, top), '%s%d' % (acc, top), '0'))
    return top

def sqr_ops(n=8):
    """t[0..2n-1] = a^2"""
    o = [('mov', 'e%d' % i, '0') for i in range(2 * n)] + [('mov', 'o%d' % i, '0') for i in range(2 * n)]
    for i in range(n - 1):
        # products a_i * a_j (j > i) land at word i + j; odd positions go to o (one word down), even to e
        od = [('a%d' % i, 'a%d' % j) for j in range(i + 1, n, 2)]
        ev = [('a%d' % i, 'a%d' % j) for j in range(i + 2, n, 2)]
        if od: row_chain(o, 'o', 2 * i, od, True)
        if ev: row_chain(o, 'e', 2 * i + 2, ev, True)
    # t = 2 * (e + o * 2^32) + diagonal
    o.append(('mov', 't0', 'e0'))
    o.append(('add.cc', 't1', 'e1', 'o0'))
    for k in range(2, 2 * n - 1): o.append(('addc.cc', 't%d' % k, 'e%d' % k, 'o%d' % (k - 1)))
    o.append(('addc', 't%d' % (2 * n - 1), 'e%d' % (2 * n - 1), 'o%d' % (2 * n - 2)))
    o.append(('add.cc', 't0', 't0', 't0'))
    for k in range(1, 2 * n - 1): o.append(('addc.cc', 't%d' % k, 't%d' % k, 't%d' % k))
    o.append(('addc', 't%d' % (2 * n - 1), 't%d' % (2 * n - 1), 't%d' % (2 * n - 1)))
    for i in range(n):
        o.append((('mad.lo.cc' if i == 0 else 'madc.lo.cc'), 't%d' % (2 * i), 'a%d' % i, 'a%d' % i, 't%d' % (2 * i)))
        o.append((('madc.hi.cc' if i < n - 1 else 'madc.hi'), 't%d' % (2 * i + 1), 'a%d' % i, 'a%d' % i, 't%d' % (2 * i + 1)))
    return o

def mul_ops(n=8):
    """t[0..2n-1] = a * b"""
    o = [('mov', 'e%d' % i, '0') for i in range(2 * n + 1)] + [('mov', 'o%d' % i, '0') for i in range(2 * n + 1)]
    for i in range(n):
        # products landing on an even word go to e, on an odd word to o (one word down), so every lo/hi
        # pair sits on an aligned register pair (the card's wide multiply-add writes an aligned pair)
        j0 = i % 2
        ev = [('a%d' % j, 'b%d' % i) for j in range(j0, n, 2)]
        od = [('a%d' % j, 'b%d' % i) for j in range(1 - j0, n, 2)]
        if ev: row_chain(o, 'e', i + j0, ev, True)
        if od: row_chain(o, 'o', i + (1 - j0) - 1, od, True)
    o.append(('mov', 't0', 'e0'))
    o.append(('add.cc', 't1', 'e1', 'o0'))
    for k in range(2, 2 * n - 1): o.append(('addc.cc', 't%d' % k, 'e%d' % k, 'o%d' % (k - 1)))
    o.append(('addc', 't%d' % (2 * n - 1), 'e%d' % (2 * n - 1), 'o%d' % (2 * n - 2)))
    return o

def red_ops(n=8):
    """r = t mod 2^(32n) - c, below 2^(32n): r[0..n-1] (inputs t0..t(2n-1), c)"""
    o = [('mov', 'r%d' % i, 't%d' % i) for i in range(n)] + [('mov', 'x', '0'), ('mov', 'y', '0')]
    # even high words times c at r[k], r[k+1] (k even); carry into x
    for k in range(0, n, 2):
        o.append((('mad.lo.cc' if k == 0 else 'madc.lo.cc'), 'r%d' % k, 't%d' % (n + k), 'c', 'r%d' % k))
        o.append(('madc.hi.cc', 'r%d' % (k + 1), 't%d' % (n + k), 'c', 'r%d' % (k + 1)))
    o.append(('addc', 'x', '0', '0'))
    # odd high words times c at r[k], r[k+1] (k odd); the last hi goes into x
    for k in range(1, n, 2):
        o.append((('mad.lo.cc' if k == 1 else 'madc.lo.cc'), 'r%d' % k, 't%d' % (n + k), 'c', 'r%d' % k))
        dst = 'r%d' % (k + 1) if k + 1 < n else 'x'
        o.append((('madc.hi.cc' if k + 1 < n else 'madc.hi'), dst, 't%d' % (n + k), 'c', dst))
    # x * 2^(32n) folds to x * c (x <= c + 1, so below 2^64): add into r[0..1], carry up
    o.append(('mul.lo', 'y', 'x', 'c'))
    o.append(('mul.hi', 'x', 'x', 'c'))
    o.append(('add.cc', 'r0', 'r0', 'y'))
    o.append(('addc.cc', 'r1', 'r1', 'x'))
    for i in range(2, n): o.append(('addc.cc', 'r%d' % i, 'r%d' % i, '0'))
    o.append(('addc', 'y', '0', '0'))
    # a last carry folds to c and cannot carry again
    o.append(('mul.lo', 'y', 'y', 'c'))
    o.append(('add.cc', 'r0', 'r0', 'y'))
    for i in range(1, n): o.append((('addc.cc' if i < n - 1 else 'addc'), 'r%d' % i, 'r%d' % i, '0'))
    return o

def fold_zero(ops, inputs):
    """drop the zeroing movs: an operand read before anything wrote it is the constant 0"""
    written = set(inputs)
    out = []
    for op in ops:
        if op[0] == 'mov' and op[2] == '0' and op[1] not in written and op[1][0] in 'eo':
            continue
        n = op[0]
        srcs = op[2:]
        srcs = tuple('0' if (x != '0' and x not in written) else x for x in srcs)
        out.append((n, op[1]) + srcs)
        written.add(op[1])
    return out

def red_secp_ops(n=8):
    """r = t mod 2^256 - 2^32 - 977 (secp256k1 field), below 2^256: h * 2^256 = h * 977 + h * 2^32"""
    o = [('mov', 'r%d' % i, 't%d' % i) for i in range(n)] + [('mov', 'x', '0'), ('mov', 'y', '0')]
    for k in range(0, n, 2):
        o.append((('mad.lo.cc' if k == 0 else 'madc.lo.cc'), 'r%d' % k, 't%d' % (n + k), 'c', 'r%d' % k))
        o.append(('madc.hi.cc', 'r%d' % (k + 1), 't%d' % (n + k), 'c', 'r%d' % (k + 1)))
    o.append(('addc', 'x', '0', '0'))
    for k in range(1, n, 2):
        o.append((('mad.lo.cc' if k == 1 else 'madc.lo.cc'), 'r%d' % k, 't%d' % (n + k), 'c', 'r%d' % k))
        dst = 'r%d' % (k + 1) if k + 1 < n else 'x'
        o.append((('madc.hi.cc' if k + 1 < n else 'madc.hi'), dst, 't%d' % (n + k), 'c', dst))
    # + h * 2^32: words t8..t14 into r1..r7, t15 into x (x may pass 2^32: the overflow goes to y)
    o.append(('add.cc', 'r1', 'r1', 't%d' % n))
    for k in range(2, n): o.append(('addc.cc', 'r%d' % k, 'r%d' % k, 't%d' % (n + k - 1)))
    o.append(('addc.cc', 'x', 'x', 't%d' % (2 * n - 1)))
    o.append(('addc', 'y', '0', '0'))
    # (x + y * 2^32) * 2^256 = x * 977 + (x + y * 977) * 2^32 + y * 2^64
    o.append(('mul.lo', 'z', 'x', 'c'))
    o.append(('mul.hi', 'w', 'x', 'c'))
    o.append(('add.cc', 'r0', 'r0', 'z'))
    o.append(('addc.cc', 'r1', 'r1', 'w'))
    for i in range(2, n): o.append(('addc.cc', 'r%d' % i, 'r%d' % i, '0'))
    o.append(('addc', 'z', '0', '0'))
    o.append(('add.cc', 'r1', 'r1', 'x'))
    o.append(('addc.cc', 'r2', 'r2', 'y'))
    for i in range(3, n): o.append(('addc.cc', 'r%d' % i, 'r%d' % i, '0'))
    o.append(('addc', 'z', 'z', '0'))
    o.append(('mul.lo', 'w', 'y', 'c'))
    o.append(('add.cc', 'r1', 'r1', 'w'))
    for i in range(2, n): o.append(('addc.cc', 'r%d' % i, 'r%d' % i, '0'))
    o.append(('addc', 'z', 'z', '0'))
    # a last carry z (0 or 1) folds to 2^32 + 977; the sum is then small and cannot carry again
    o.append(('mul.lo', 'w', 'z', 'c'))
    o.append(('add.cc', 'r0', 'r0', 'w'))
    o.append(('addc.cc', 'r1', 'r1', 'z'))
    for i in range(2, n): o.append((('addc.cc' if i < n - 1 else 'addc'), 'r%d' % i, 'r%d' % i, '0'))
    return o

def run(ops, env):
    cf = 0
    g = lambda s: 0 if s == '0' else env[s]
    for op in ops:
        n = op[0]
        if n == 'mov': env[op[1]] = g(op[2]); continue
        if n in ('mul.lo', 'mul.hi'):
            p = g(op[2]) * g(op[3]); env[op[1]] = (p & M32) if n == 'mul.lo' else (p >> 32); continue
        if n.startswith('mad') :
            p = g(op[2]) * g(op[3]); part = (p & M32) if '.lo' in n else (p >> 32)
            s = part + g(op[4]) + (cf if n.startswith('madc') else 0)
        else:
            s = g(op[2]) + g(op[3]) + (cf if n.startswith('addc') else 0)
        if not n.endswith('.cc') and s > M32: raise Exception('lost carry in %r' % (op,))
        env[op[1]] = s & M32
        if n.endswith('.cc'): cf = s >> 32
    return env

def words(x, k, pre): return {'%s%d' % (pre, i): (x >> (32 * i)) & M32 for i in range(k)}
def val(env, pre, k): return sum(env['%s%d' % (pre, i)] << (32 * i) for i in range(k))

def test(N=20000):
    rnd = random.Random(1)
    A8 = ['a%d' % i for i in range(8)]; B8 = ['b%d' % i for i in range(8)]
    for c in (189, 36113, 59):
        P = (1 << 256) - c
        for _ in range(N):
            pick = lambda: rnd.choice([rnd.getrandbits(256), (1 << 256) - 1 - rnd.getrandbits(20), rnd.getrandbits(rnd.randint(1, 256)), (1 << 256) - 1, sum(rnd.choice([0, 0xffffffff]) << (32 * k) for k in range(8))])
            a, b = pick(), pick()
            e = run(fold_zero(sqr_ops(), A8), words(a, 8, 'a')); assert val(e, 't', 16) == a * a
            e = run(fold_zero(mul_ops(), A8 + B8), dict(words(a, 8, 'a'), **words(b, 8, 'b'))); assert val(e, 't', 16) == a * b
            t = rnd.choice([a * b, (1 << 512) - 1 - rnd.getrandbits(30), a * a])
            e = run(red_ops(), dict(words(t, 16, 't'), c=c)); r = val(e, 'r', 8)
            assert r < (1 << 256) and r % P == t % P
            e = run(fused(sqr_ops(), red_ops(), A8), dict(words(a, 8, 'a'), c=c)); r = val(e, 'r', 8)
            assert r < (1 << 256) and r % P == (a * a) % P
            e = run(red_ops_aligned(), dict(words(t, 16, 't'), c=c)); r = val(e, 'r', 8)
            assert r < (1 << 256) and r % P == t % P
            Q = (1 << 256) - (1 << 32) - 977
            e = run(red_ops_aligned(secp=True), dict(words(t, 16, 't'), c=977)); r = val(e, 'r', 8)
            assert r < (1 << 256) and r % Q == t % Q
            e = run(red_secp_ops(), dict(words(t, 16, 't'), c=977)); r = val(e, 'r', 8)
            assert r < (1 << 256) and r % Q == t % Q
    print('gen_eo: mul, sqr and both reductions checked')

def emit(ops):
    A = lambda s: s if s == '0' else '%%[%s]' % s
    out = []
    for op in ops:
        n = op[0]
        if n in ('mad.lo', 'mad.hi') and op[4] == '0':
            out.append('mul.%s.u32 %s, %s, %s;' % (n[-2:], A(op[1]), A(op[2]), A(op[3]))); continue
        if n == 'mov': out.append('mov.u32 %s, %s;' % (A(op[1]), A(op[2])))
        else: out.append('%s.u32 %s;' % (n, ', '.join(A(x) for x in op[1:])))
    return '\n'.join('        "%s\\n\\t"' % l for l in out)

def regs(ops):
    s = []
    for op in ops:
        for x in op[1:]:
            if x != '0' and x not in s: s.append(x)
    return s

def c_function(name, ops, ins, outs):
    rs = regs(ops)
    scratch = [r for r in rs if r not in ins and r not in outs]
    cons = ['[%s] "%s"(%s)' % (r, '+r' if r in ins else '=&r', r) for r in outs] + ['[%s] "=&r"(%s)' % (r, r) for r in scratch]
    icons = ['[%s] "r"(%s)' % (r, r) for r in ins if r not in outs and r in rs]
    decl = ', '.join(r for r in rs if r not in ins)
    return decl, '    asm(\n' + emit(ops) + '\n        : ' + ', '.join(cons) + '\n        : ' + ', '.join(icons) + ');\n'

def header():
    split = lambda v, s, off=0: ''.join('    uint %s%d = (uint)%s[%d], %s%d = (uint)(%s[%d] >> 32);\n' % (v, 2 * i, s, off + i, v, 2 * i + 1, s, off + i) for i in range(4))
    pack = lambda d, v, cnt: ''.join('    %s[%d] = (ulong)%s%d | ((ulong)%s%d << 32);\n' % (d, i, v, 2 * i, v, 2 * i + 1) for i in range(cnt))
    A = ['a%d' % i for i in range(8)]; B = ['b%d' % i for i in range(8)]; T = ['t%d' % i for i in range(16)]; R = ['r%d' % i for i in range(8)]
    out = '// generated by tools/bc3gpu/gen_eo.py\n'
    d, body = c_function('sqr', fold_zero(sqr_ops(), A), A, T)
    out += 'DEVICE void eo_sqrw4(ulong *t, const ulong *a)\n{\n' + split('a', 'a') + '    uint %s;\n' % d + body + ''.join('    t[%d] = (ulong)t%d | ((ulong)t%d << 32);\n' % (i, 2 * i, 2 * i + 1) for i in range(8)) + '}\n'
    d, body = c_function('mul', fold_zero(mul_ops(), A + B), A + B, T)
    out += 'DEVICE void eo_mulw4(ulong *t, const ulong *a, const ulong *b)\n{\n' + split('a', 'a') + split('b', 'b') + '    uint %s;\n' % d + body + ''.join('    t[%d] = (ulong)t%d | ((ulong)t%d << 32);\n' % (i, 2 * i, 2 * i + 1) for i in range(8)) + '}\n'
    d, body = c_function('red', red_ops(), T + ['c'], R)
    out += '// r = t (8 limbs) modulo 2^256 - c, below 2^256\nDEVICE void eo_redw4(ulong *r, const ulong *t, uint c)\n{\n' + ''.join('    uint t%d = (uint)t[%d], t%d = (uint)(t[%d] >> 32);\n' % (2 * i, i, 2 * i + 1, i) for i in range(8)) + '    uint %s;\n' % d + body + pack('r', 'r', 4) + '}\n'
    d, body = c_function('reds', red_secp_ops(), T + ['c'], R)
    out += '// r = t (8 limbs) modulo the secp256k1 prime, below 2^256\nDEVICE void eo_redw4_secp(ulong *r, const ulong *t)\n{\n    uint c = 977;\n' + ''.join('    uint t%d = (uint)t[%d], t%d = (uint)(t[%d] >> 32);\n' % (2 * i, i, 2 * i + 1, i) for i in range(8)) + '    uint %s;\n' % d + body + pack('r', 'r', 4) + '}\n'
    return out

def red_ops_aligned(n=8, secp=False):
    """as red_ops / red_secp_ops, with the odd high words' products in their own aligned accumulator s
    (word k at s[k-1]) added in afterwards, so every wide multiply-add writes an aligned register pair"""
    o = [('mov', 'r%d' % i, 't%d' % i) for i in range(n)]
    for k in range(0, n, 2):
        o.append((('mad.lo.cc' if k == 0 else 'madc.lo.cc'), 'r%d' % k, 't%d' % (n + k), 'c', 'r%d' % k))
        o.append(('madc.hi.cc', 'r%d' % (k + 1), 't%d' % (n + k), 'c', 'r%d' % (k + 1)))
    o.append(('addc', 'x', '0', '0'))
    for k in range(1, n, 2):
        o.append(('mul.lo', 's%d' % (k - 1), 't%d' % (n + k), 'c'))
        o.append(('mul.hi', 's%d' % k, 't%d' % (n + k), 'c'))
    # r[1..n-1] += s[0..n-2], x += s[n-1] (+ carry)
    o.append(('add.cc', 'r1', 'r1', 's0'))
    for k in range(2, n): o.append(('addc.cc', 'r%d' % k, 'r%d' % k, 's%d' % (k - 1)))
    o.append(('addc', 'x', 'x', 's%d' % (n - 1)))
    full = red_secp_ops(n) if secp else red_ops(n)
    # reuse the tail of the original (everything after x is complete)
    if secp:
        i = full.index(('add.cc', 'r1', 'r1', 't%d' % n))
    else:
        i = full.index(('mul.lo', 'y', 'x', 'c'))
    return o + [('mov', 'y', '0')] + full[i:]

def fused(prod_ops, red, inputs):
    """product then reduction as one list: the product's t0..t15 feed the reduction directly"""
    return fold_zero(prod_ops, inputs) + red

def asm_block(ops, ins, outs):
    """one asm statement; every other register is local to the block (.reg), so the compiler is free to
    place the accumulators where its wide multiply-add wants them"""
    rs = regs(ops)
    local = [r for r in rs if r not in ins and r not in outs]
    cons = ['[%s] "=r"(%s)' % (r, r) for r in outs]
    icons = ['[%s] "r"(%s)' % (r, r) for r in ins if r in rs]
    A = lambda x: x if x == '0' else ('%%[%s]' % x if (x in ins or x in outs) else '_' + x)
    lines = ['{', '.reg .u32 %s;' % ', '.join('_' + r for r in local)] if local else ['{']
    for op in ops:
        n = op[0]
        if n in ('mad.lo', 'mad.hi') and op[4] == '0':
            lines.append('mul.%s.u32 %s, %s, %s;' % (n[-2:], A(op[1]), A(op[2]), A(op[3]))); continue
        if n == 'mov': lines.append('mov.u32 %s, %s;' % (A(op[1]), A(op[2]))); continue
        lines.append('%s.u32 %s;' % (n, ', '.join(A(x) for x in op[1:])))
    lines.append('}')
    return '    asm(\n' + '\n'.join('        "%s\\n\\t"' % l for l in lines) + '\n        : ' + ', '.join(cons) + '\n        : ' + ', '.join(icons) + ');\n'

ALIGNED_RED = True
def RED(secp): return red_ops_aligned(secp=secp) if ALIGNED_RED else (red_secp_ops() if secp else red_ops())

def fused_header():
    A = ['a%d' % i for i in range(8)]; B = ['b%d' % i for i in range(8)]; R = ['r%d' % i for i in range(8)]
    ua = ''.join('    uint a%d = (uint)a[%d], a%d = (uint)(a[%d] >> 32);\n' % (2 * i, i, 2 * i + 1, i) for i in range(4))
    ub = ''.join('    uint b%d = (uint)b[%d], b%d = (uint)(b[%d] >> 32);\n' % (2 * i, i, 2 * i + 1, i) for i in range(4))
    pk = ''.join('    r[%d] = (ulong)r%d | ((ulong)r%d << 32);\n' % (i, 2 * i, 2 * i + 1) for i in range(4))
    out = '// generated by tools/bc3gpu/gen_eo.py: multiply or square, then reduce, in one block\n'
    for name, prod, ins in (('sqr', sqr_ops(), A), ('mul', mul_ops(), A + B)):
        for rname, red, cdecl in (('', RED(False), ''), ('_secp', RED(True), '    uint c = 977;\n')):
            ops = fused(prod, red, ins)
            args = 'ulong *r, const ulong *a' + (', const ulong *b' if name == 'mul' else '') + (', uint c' if not rname else '')
            out += 'DEVICE void eo_%s_red%s(%s)\n{\n' % (name, rname, args) + ua + (ub if name == 'mul' else '') + cdecl
            out += '    uint %s;\n' % ', '.join(R) + asm_block(ops, ins + ['c'], R) + pk + '}\n'
    return out

if __name__ == '__main__':
    if sys.argv[1:2] == ['test']: test(int(sys.argv[2]) if len(sys.argv) > 2 else 5000)
    elif sys.argv[1:2] == ['fused']: sys.stdout.write(fused_header())
    else: sys.stdout.write(header())
