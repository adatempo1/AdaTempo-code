"""Target issue time, independent of controller and physics integration."""


def target_alpha(mode, index, count):
    if mode == 'E':
        assert count == 1
        return 1.0
    if mode in ('A', 'B'):
        return index / count
    if count != 5:
        raise ValueError('C/D require five 10ms intervals')
    if mode == 'C':
        # Commands at t=0,10,20,30,40ms. Full target held from 20 to 50ms.
        return min((index - 1) / 2.0, 1.0)
    if mode == 'D':
        return 1.0
    raise ValueError(mode)
