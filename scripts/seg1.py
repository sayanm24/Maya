import numpy as np, cv2
from PIL import Image
from rembg import remove, new_session
im=Image.open('base2x.png').convert('RGB')
cut=remove(im, session=new_session('isnet-anime'), alpha_matting=True)
cut.save('cut2x.png')
a=np.array(cut)[...,3]
rgb=np.array(im)
lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
L=lab[...,0]*100/255; A=lab[...,1]-128; B=lab[...,2]-128
chroma=np.hypot(A,B)
fg=a>128
skin=fg&(L>45)&(A>6)&(chroma>10)
shirt=fg&(L>62)&(chroma<=12)&~skin
dark=fg&(L<38)
cls=np.zeros(a.shape,np.uint8); cls[fg]=4; cls[skin]=1; cls[shirt]=2; cls[dark]=3
np.save('cls.npy',cls)
pal=np.array([[255,0,255],[255,180,120],[120,200,255],[40,40,40],[0,255,0]],np.uint8)
Image.fromarray(pal[cls]).resize((512,768),Image.NEAREST).save('/tmp/cls.png')
