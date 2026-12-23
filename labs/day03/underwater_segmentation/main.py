import argparse
from pathlib import Path
from data import ROOT, MANIFEST, audit, read, split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/default.json')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('audit')
    s = sub.add_parser('split')
    s.add_argument('--force', action='store_true')
    s.add_argument('--seed', type=int)
    p = sub.add_parser('preview')
    p.add_argument('--count', type=int, default=5)
    t = sub.add_parser('train')
    e = sub.add_parser('evaluate')
    for cmd in (p,t):
        cmd.add_argument('--gain', type=float, nargs=2)
        cmd.add_argument('--clip', type=float)
        cmd.add_argument('--tiles', type=int)
    for cmd in (t,e):
        cmd.add_argument('--condition', choices=list('ABCD'), required=True)
        cmd.add_argument('--seed', type=int, default=42)
        cmd.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    e.add_argument('--cross', action='store_true', help='A model with selected input')
    e.add_argument('--official-test', action='store_true')
    sub.add_parser('summarize')
    args = parser.parse_args()
    cfg = read(args.config)
    for k in ('gain','clip','tiles'):
        if getattr(args,k,None) is not None:
            cfg[k] = getattr(args,k)
    if not (0 < cfg['gain'][0] <= cfg['gain'][1] and cfg['clip'] > 0
            and 1 <= cfg['tiles'] <= min(cfg['size']) and all(x>0 and x%8==0 for x in cfg['size'])):
        parser.error('Check gain, clip, tiles and size (multiples of 8)')
    if args.cmd == 'audit':
        audit()
    elif args.cmd == 'split':
        split(cfg['split_seed'] if args.seed is None else args.seed, args.force)
    elif args.cmd == 'summarize':
        from report import summarize
        summarize()
    elif not MANIFEST.exists():
        parser.error('Run split first')
    elif args.cmd == 'preview':
        from color import preview
        preview(read(MANIFEST)['groups']['train'][:args.count], cfg)
    else:
        from engine import run
        run(args, cfg)


if __name__ == '__main__':
    main()
