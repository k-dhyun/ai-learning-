import hashlib
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from color import sample, correct, panel
from data import OUT, MANIFEST, NAMES, PALETTE, dump, read, scan, table
from report import metrics


def block(i, o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        w = width
        self.enc = nn.ModuleList([block(3,w), block(w,2*w), block(2*w,4*w)])
        self.pool = nn.MaxPool2d(2)
        self.middle = block(4*w,8*w)
        self.up = nn.ModuleList(nn.ConvTranspose2d(2*c,c,2,2) for c in (4*w,2*w,w))
        self.dec = nn.ModuleList(block(2*c,c) for c in (4*w,2*w,w))
        self.head = nn.Conv2d(w,8,1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.middle(x)
        for up, dec, skip in zip(self.up,self.dec,reversed(skips)):
            x = dec(torch.cat([up(x),skip], dim=1))
        return self.head(x)


def tensor(im):
    return torch.from_numpy(np.array(im)).permute(2,0,1).float().div_(255)


class Pairs(Dataset):
    def __init__(self, rows, cfg, condition, train):
        self.rows, self.cfg, self.condition, self.train = rows, cfg, condition, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        im, y = sample(self.rows[index], self.cfg)
        x = tensor(correct(im, self.condition, self.cfg))
        y = torch.from_numpy(y).long()
        if self.train and random.random() < self.cfg['flip']:
            x, y = x.flip(-1), y.flip(-1)
        return x,y


def confusion(y, pred):
    return np.bincount((8*y + pred).ravel(), minlength=64).reshape(8,8)


def train(model, device, groups, cfg, condition, folder):
    loaders = [DataLoader(Pairs(groups[s],cfg,condition,s=='train'), batch_size=cfg['batch'],
                          shuffle=s=='train', num_workers=cfg['workers'],
                          persistent_workers=cfg['workers']>0) for s in ('train','val')]
    counts = np.array([sum(r[c] for r in groups['train']) for c in NAMES])
    weights = 1 / np.sqrt(counts.clip(min=1))
    weights /= weights.mean()
    dump(folder / 'weights.json', dict(zip(NAMES, weights.tolist())))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    start = time.perf_counter()
    best, stale, history = -1, 0, []
    for epoch in range(1, cfg['epochs']+1):
        losses = []
        cm = np.zeros((8,8), dtype=np.int64)
        for training, loader in zip((True,False), loaders):
            model.train(training)
            total = 0.
            with torch.set_grad_enabled(training):
                for x,y in loader:
                    if training:
                        opt.zero_grad(set_to_none=True)
                    logits = model(x.to(device))
                    loss = criterion(logits, y.to(device))
                    if training:
                        loss.backward()
                        opt.step()
                    else:
                        cm += confusion(y.numpy(), logits.argmax(1).cpu().numpy())
                    total += loss.item()*len(x)
            losses.append(total/len(loader.dataset))
        scores, _ = metrics(cm)
        row = dict(epoch=epoch, train_loss=losses[0], val_loss=losses[1], **scores,
                   elapsed_s=time.perf_counter()-start)
        history.append(row)
        table(folder / 'history.csv',history)
        print(epoch, losses, 'val mIoU', scores['miou'], flush=True)
        if scores['miou'] > best:
            best, stale = scores['miou'], 0
            torch.save(model.state_dict(), folder / 'best.pt')
            dump(folder / 'best.json', row)
        else:
            stale += 1
            if stale >= cfg['patience']:
                break
    dump(folder / 'completed.json', dict(train_s=time.perf_counter()-start, epochs=epoch))


@torch.inference_mode()
def evaluate(model, device, rows, cfg, condition, folder, meta):
    model.eval()
    folder.mkdir(parents=True, exist_ok=False)
    total = np.zeros((8,8), dtype=np.int64)
    failures, samples = {}, []
    correction_s = inference_s = 0.

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    for i, row in enumerate(rows):
        im, y = sample(row,cfg)
        if i == 0:
            warm = tensor(correct(im,condition,cfg))[None].to(device)
            model(warm)
            sync()
        t = time.perf_counter()
        adjusted = correct(im,condition,cfg)
        correction_s += time.perf_counter()-t
        x = tensor(adjusted)[None].to(device)
        sync()
        t = time.perf_counter()
        logits = model(x)
        sync()
        inference_s += time.perf_counter()-t
        pred = logits.argmax(1)[0].cpu().numpy()
        cm = confusion(y,pred)
        total += cm
        scores, classes = metrics(cm)
        samples.append(dict(id=row['id'], **scores))
        worst = [v for v in classes if v['pixels'] and v['iou'] < failures.get(v['class'], (2,))[0]]
        if i < 5 or worst:
            grid = panel([('Original',im), (condition,adjusted), ('GT',Image.fromarray(PALETTE[y])),
                          ('Prediction', Image.fromarray(PALETTE[pred]))])
            if i < 5:
                grid.save(folder / f"example_{row['id']}.png")
            for v in worst:
                failures[v['class']] = (v['iou'],row['id'],grid)
    for c, (_,key,grid) in failures.items():
        grid.save(folder / f'worst_{c}_{key}.png')
    scores, classes = metrics(total)
    table(folder / 'samples.csv',samples)
    table(folder / 'classes.csv',classes)
    table(folder / 'confusion.csv',[dict(gt=c,**dict(zip(NAMES,r))) for c,r in zip(NAMES,total.tolist())])
    summary = dict(**meta, **scores, n=len(rows), correction_ms=1000*correction_s/len(rows),
                   inference_ms=1000*inference_s/len(rows))
    table(folder / 'summary.csv',[summary])
    dump(folder / 'summary.json',summary)
    print(summary)


def run(args,cfg):
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    hardware = torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'
    print(device,hardware,flush=True)
    manifest = read(MANIFEST)
    groups = manifest['groups']
    fingerprint = hashlib.sha256(MANIFEST.read_text(encoding='utf8').encode()).hexdigest()
    training = args.cmd == 'train'
    source = 'A' if not training and args.cross else args.condition
    folder = OUT / 'runs' / source / str(seed)
    if training:
        folder.mkdir(parents=True, exist_ok=False)
        dump(folder / 'config.json',dict(settings=cfg, manifest=fingerprint, split_seed=manifest['seed'],
                                       device=str(device), hardware=hardware, torch=str(torch.__version__),
                                       condition=source, seed=seed))
        train(UNet(cfg['width']).to(device),device,groups,cfg,source,folder)
        return
    saved = read(folder / 'config.json')
    if saved['manifest'] != fingerprint:
        raise SystemExit('Split differs from training')
    cfg = saved['settings']
    elapsed = read(folder / 'completed.json')['train_s']
    model = UNet(cfg['width']).to(device)
    model.load_state_dict(torch.load(folder / 'best.pt',map_location=device,weights_only=True))
    mode = 'cross' if args.cross else 'matched'
    split = 'TEST' if args.official_test else 'internal'
    if args.official_test:
        print('OFFICIAL TEST / 최종 평가',flush=True)
        if args.cross:
            raise SystemExit('Cross analysis is internal only')
        rows, errors, _ = scan('TEST')
        if errors or len(rows)!=110:
            raise SystemExit('Check TEST audit')
    else:
        rows = groups[split]
    dest = OUT / 'evaluations' / split / mode / args.condition / str(seed)
    protocol = hashlib.sha256(str(sorted(cfg.items())).encode()).hexdigest()
    meta = dict(split=split,mode=mode,model=source,condition=args.condition,seed=seed,
                manifest=fingerprint,protocol=protocol,hardware=hardware,train_s=elapsed)
    evaluate(model,device,rows,cfg,args.condition,dest,meta)
