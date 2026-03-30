import slangpy as spy
import numpy as np

from App import App
from Utility import *

# load reference image
reference = np.array(spy.Bitmap('caustic.jpg'), dtype = np.float32) / 255.0
# set width and height
width = reference.shape[1]
height = reference.shape[0]
dimension = spy.float2(height - 0.5, width - 0.5)
# initialize window
app = App(title = 'Energy Redistribution Path Tracing', width = width, height = height, gui = False)
# setup framebuffer
pixels = np.zeros((height, width, 4), dtype = np.float32)
pixels[:, :, 3] = 1.0
spp = np.zeros((height, width), dtype = np.float32)

k = 50 # chain length
radius = 3
step = 0
frame = 0
mod = width * height
x, y, z = spy.float2(), spy.float2(), spy.float2()
f_x, f_y = spy.float3(), spy.float3()
e_eva, e_d = 0.0, 0.0
update = 2000 / k

while(app.process_event()):
    if step == 0:
        # evaluate e_eva and e_d for redistribution step at the beginning of new round
        e_eva = 0.0
        for m in range(256):
            x = spy.float2(np.random.uniform(0, dimension.x), np.random.uniform(0, dimension.y))
            e_eva = streaming_average(e_eva, luminance(sample(x, reference)), m)
        e_d = e_eva / k
        frame += 1
        pixels *= ((frame - 1.0) / frame)
        pixels[:, :, 3] = 1.0
    # path tracing step
    x = spy.float2(int(step / width), step % width)
    f_x = sample(x, reference)
    # redistribution pass
    if spy.math.length(f_x) > 0:
        e = luminance(f_x)
        chains = int(np.random.uniform(0, 1) + e / (k * e_d))
        for i in range(chains):
            y = x
            f_y = f_x
            for i in range(k):
                z = mutation(y, radius, dimension)
                f_z = perturbation(y, f_y, z, reference)
                q = acceptance(luminance(f_y), luminance(f_z))
                if np.random.uniform(0, 1) <= q:
                    y = z
                    f_y = f_z
                y_color = stablize(e_d * f_y / luminance(f_y)) / frame
                accumulate(pixels, y, y_color, spp)
    if step % update == 0:
        app.direct_display(pixels)
    step = (step + 1) % mod