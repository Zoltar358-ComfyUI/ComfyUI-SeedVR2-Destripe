"""Local phase-averaged correction for vertical SeedVR2 artifacts."""
import torch.nn.functional as F
__version__ = "1.0.1"
import torch


class SeedVR2Destripe:
    CATEGORY = 'Zoltar358/Image'
    FUNCTION = 'apply'
    RETURN_TYPES = ('IMAGE',)
    DESCRIPTION = 'Reduce repeating vertical bands after upscaling, before resizing. Skin mode uses a warm RGB color range, not face detection.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'image': ('IMAGE',),
            'spacing': ('INT', {'default': 16, 'min': 2, 'max': 64, 'tooltip': 'Stripe period in output pixels.'}),
            'strength': ('FLOAT', {'default': 1.0, 'min': 0., 'max': 2., 'step': .05, 'tooltip': 'Zero bypasses correction. Excess can invert stripes.'}),
            'detail_protection': ('FLOAT', {'default': 1., 'min': 0., 'max': 4., 'step': .1, 'tooltip': 'Higher values exclude textured regions from the stripe estimate.'}),
            'skin_only': ('BOOLEAN', {'default': True, 'tooltip': 'Use a soft warm-color mask. Disable for other colors or lighting.'})}}

    def apply(self, image, spacing=16, strength=1., detail_protection=1., skin_only=True):
        h, w = image.shape[1:3]
        if not strength or w < spacing * 4 or h < 8 or not len(image):
            return (image,)
        device = torch.device('cuda') if torch.cuda.is_available() else image.device
        result = image.clone()
        print(f'[ZoltarDestripe] processing {w}x{h} on {device}', flush=True)

        def smooth(x, width, height, sigma=None):
            for axis, size in ((-1, width), (-2, height)):
                n = x.size(axis)
                idx = torch.arange(1-size, n, device=device) + (size-1-size//2)
                idx = (idx + n-1).remainder(2*n-2).sub(n-1).abs()
                t = x.index_select(axis, idx)
                if sigma:
                    k = torch.arange(size, device=device).float() - size//2
                    k = torch.softmax(-k.square()/(2*sigma**2), dim=0)
                    x = F.conv2d(t, k.view(1,1,1,size) if axis==-1 else k.view(1,1,size,1))
                else:
                    x = F.avg_pool2d(t, (1,size) if axis==-1 else (size,1), stride=1)
            return x

        for i, frame in enumerate(image):
            rgb = frame[..., :3].to(device, torch.float32) * 255
            r,g,b = rgb.unbind(-1)
            y = (.299*r + .587*g + .114*b)[None,None]
            mask = torch.ones_like(y)
            if skin_only:
                warm = (r>g+18)&(g>b+10)&(g>65)&(b>35)&(y[0,0]<242)
                mask = smooth(warm[None,None].float(),41,41,5)
            res = y - smooth(y,41,41,5)
            weights = mask * torch.exp(-smooth(res.square(),33,33,4)*detail_protection/200)

            def phase(v):
                groups = F.pad(v,(0,-w%spacing)).reshape(1,h,-1,spacing).permute(0,3,1,2)
                return smooth(smooth(groups,12,160),4,80)

            estimate = phase(res.clamp(-20,20)*weights)/phase(weights).clamp_min(.15)
            estimate -= estimate.mean(1,keepdim=True)
            delta = estimate.clamp(-3,3).permute(0,2,3,1).reshape(h,-1)[:,:w]*mask[0,0]*strength
            result[i,...,:3].copy_(((rgb-delta[...,None])/255).clamp(0,1))
        return (result,)

NODE_CLASS_MAPPINGS = {'ZoltarSeedVR2Destripe': SeedVR2Destripe}
NODE_DISPLAY_NAME_MAPPINGS = {'ZoltarSeedVR2Destripe': 'SeedVR2 Destripe (Zoltar358)'}