import numpy as np, json, os, zipfile
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer, Group
d = np.load('layers.npz'); N = {k.split('_', 1)[1]: k for k in d.files}
tree = [
 ('BackHair', None), ('Thighs', None), ('Skirt', None),
 ('Body', [('Neck', None), ('Body', None), ('Chain', None),
           ('Arm_L', [('UpperArm_L', None), ('Forearm_L', None), ('Hand_L', None)]),
           ('Arm_R', [('UpperArm_R', None), ('Forearm_R', None), ('Hand_R', None), ('Watch', None)])]),
 ('Head', [('Face', None), ('Mole', None), ('Blush', None),
           ('Eye_L', [('EyeWhite_L', None), ('Iris_L', None), ('Highlight_L', None), ('LowerLid_L', None), ('UpperLid_L', None)]),
           ('Eye_R', [('EyeWhite_R', None), ('Iris_R', None), ('Highlight_R', None), ('LowerLid_R', None), ('UpperLid_R', None)]),
           ('Brow_L', None), ('Brow_R', None),
           ('Mouth', [('MouthInner', None), ('Teeth', None), ('LipLower', None), ('LipUpper', None)]),
           ('Bangs', None), ('FaceStrand', None)]),
 ('SideHair_L', None), ('SideHair_R', None)]
hidden = {'Blush'}
psd = PSDImage.new('RGBA', (2048, 3072))
os.makedirs('png_layers', exist_ok=True); offsets = {}
def mk(name):
    a = d[N[name]]; ys, xs = np.where(a[..., 3] > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    im = Image.fromarray(a[y0:y1, x0:x1]); im.save(f'png_layers/{name}.png'); offsets[name] = [int(x0), int(y0)]
    L = PixelLayer.frompil(im, psd, name, int(y0), int(x0))
    if name in hidden: L.visible = False
    return L
def build(items, parent):
    for name, kids in items:
        if kids is None: parent.append(mk(name))
        else:
            g = Group.new(parent, name); build(kids, g)
build(tree, psd)
psd.save('maya.psd')
json.dump(offsets, open('png_layers/offsets.json', 'w'), indent=1)
chk = PSDImage.open('maya.psd'); print('layers:', len(list(chk.descendants())))
chk.composite().save('/tmp/psd_comp.png')
with zipfile.ZipFile('maya_layers_png.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir('png_layers'): z.write(f'png_layers/{f}', f'png_layers/{f}')
print(os.path.getsize('maya.psd') // 1024, 'KB')
