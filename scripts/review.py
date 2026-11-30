import numpy as np, json
from PIL import Image
d=np.load('layers.npz'); names={k.split('_',1)[1]:k for k in d.files}
order=['BackHair','Thighs','Skirt','Neck','Body','Chain','UpperArm_L','Forearm_L','Hand_L','UpperArm_R','Forearm_R','Hand_R','Watch','Face','Mole','Blush',
'EyeWhite_L','Iris_L','Highlight_L','UpperLid_L','LowerLid_L','EyeWhite_R','Iris_R','Highlight_R','UpperLid_R','LowerLid_R','Brow_L','Brow_R',
'MouthInner','Teeth','LipLower','LipUpper','SideHair_L','SideHair_R','Bangs','FaceStrand']
hidden={'Blush','MouthInner','Teeth'}
json.dump(order,open('order.json','w'))
def comp(skip=()):
    c=Image.new('RGBA',(2048,3072),(255,0,255,255))
    for n in order:
        if n in hidden or n in skip: continue
        c.alpha_composite(Image.fromarray(d[names[n]]))
    return c.convert('RGB')
full=comp(); full.save('/tmp/comp.png')
orig=Image.open('cut2x.png'); o=Image.new('RGBA',orig.size,(255,0,255,255)); o.alpha_composite(orig)
side=Image.new('RGB',(1024,768)); side.paste(o.convert('RGB').resize((512,768)),(0,0)); side.paste(full.resize((512,768)),(512,0)); side.save('/tmp/side.png')
# exploded: no front hair, no face features
ex=comp(skip={'SideHair_L','SideHair_R','Bangs','FaceStrand'})
ex.crop((600,150,1500,1800)).resize((450,825)).save('/tmp/nohair.png')
nf=comp(skip={'SideHair_L','SideHair_R','Bangs','FaceStrand','EyeWhite_L','Iris_L','Highlight_L','UpperLid_L','LowerLid_L','EyeWhite_R','Iris_R','Highlight_R','UpperLid_R','LowerLid_R','Brow_L','Brow_R','LipLower','LipUpper','Mole'})
nf.crop((820,230,1260,760)).save('/tmp/bareface.png')
full.crop((820,230,1260,760)).save('/tmp/faceC.png')
