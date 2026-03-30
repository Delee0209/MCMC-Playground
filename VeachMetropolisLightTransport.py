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
app = App(title = 'Veach Metropolis Light Transport', width = width, height = height, gui = False)
# setup framebuffer
pixels = np.zeros((height, width, 4), dtype = np.float32)
pixels[:, :, 3] = 1.0
spp = np.zeros((height, width), dtype = np.float32)

# MCMC parameters
k = 10000 # chain length
radius = 3
step = 0
n = height * width # parameter for progressive display
interval = 10000
x, y = spy.float2(), spy.float2()
f_x, f_y = spy.float3(), spy.float3()
a, b = 1.0, 1.0
update = 1000

# MCMC loop
while(app.process_event()):
    if step%k == 0:
        # evaluate b (global normalization factor)
        b = 0.0
        x = spy.float2(0)
        f_x = spy.float3(0.0)
        for m in range(256):
            xi = spy.float2(np.random.uniform(0, dimension.x), np.random.uniform(0, dimension.y))
            f_xi = sample(xi, reference)
            b = streaming_average(b, luminance(f_xi) * (height * width), m)
            if luminance(f_xi) > luminance(f_x):
                x = xi
                f_x = f_xi
        x_color = stablize((b / n) * f_x / luminance(f_x))
        accumulate(pixels, x, x_color, spp)
    else:
        # mutation proposal
        y = mutation(x, radius, dimension)
        f_y = perturbation(x, f_x, y, reference)
        # calculate acceptance
        a = acceptance(luminance(f_x), luminance(f_y))
        # accumulate sample (using expected value accumulation)
        x_color = stablize((1.0 - a) * (b / n) * f_x / luminance(f_x))
        accumulate(pixels, x, x_color, spp)
        y_color = stablize(a * (b / n) * f_y / luminance(f_y))
        accumulate(pixels, y, y_color, spp)
        # metropolis acceptance process
        if np.random.uniform(0, 1) <= a:
            x = y
            f_x = f_y
        # accumulate sample (without expected value)
        # x_color = stablize((b / n) * f_x / luminance(f_x))
        # accumulate(pixels, x, x_color, spp)
    # update the denominator per 1000 step for progressive display (for offline -> divide the expected total mutation count)
    if step % interval == 0 and n < step:
        pixels *= (n / step)
        n = step
        pixels[:, :, 3] = 1.0
    # display the current framebuffer
    if step % update == 0:
        app.direct_display(pixels)
    # update step
    step += 1
