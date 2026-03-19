import sys
import timm

def check(name, f):
    m = timm.create_model(name, pretrained=False)
    f.write(f'\n=== {name} backbone.named_children() ===\n')
    for child_name, mod in m.named_children():
        nparams = sum(p.numel() for p in mod.parameters())
        f.write(f'  {child_name:<20} params={nparams:>10,}\n')

    f.write(f'\n=== {name} feature blocks ===\n')
    if hasattr(m, 'features'):
        for child_name, mod in m.features.named_children():
            nparams = sum(p.numel() for p in mod.parameters())
            f.write(f'  {child_name:<20} params={nparams:>10,}\n')
    elif hasattr(m, 'blocks'):
        for child_name, mod in m.blocks.named_children():
            nparams = sum(p.numel() for p in mod.parameters())
            f.write(f'  {child_name:<20} params={nparams:>10,}\n')

with open('model_params.txt', 'w', encoding='utf-8') as f:
    check('densenet121', f)
    check('efficientnet_b0', f)
