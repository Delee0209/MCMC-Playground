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
app = App(title = 'Jump Restore Light Transport', width = width, height = height, gui = False)
# setup framebuffer
pixels = np.zeros((height, width, 4), dtype = np.float32)
pixels[:, :, 3] = 1.0
spp = np.zeros((height, width), dtype = np.float32)

# MCMC parameters
k = 10000 # chain / tour length
expected_lifetime = 5 # expected local tour length
radius = 3
step = 0
n = width * height # parameter for progressive display
interval = 1000
x, y = spy.float2(), spy.float2()
f_x, f_y = spy.float3(), spy.float3()
a, b, c = 1.0, 1.0, 1.0
t, t1, t2, ti = 0.0, 0.0, 0.0, 0.0
update = 1000

# MCMC loop
while(app.process_event()):
    if step % k == 0: # the initial tour
        # evaluate b (global normalization factor)
        b, c = 0.0, 0.0
        x = spy.float2(0)
        f_x = spy.float3(0.0)
        for m in range(256):
            xi = spy.float2(np.random.uniform(0, dimension.x), np.random.uniform(0, dimension.y))
            f_xi = sample(xi, reference)
            b = streaming_average(b, luminance(f_xi) * (height * width), m)
            c = streaming_average(c, luminance(f_xi), m)
            if luminance(f_xi) > luminance(f_x):
                x = xi
                f_x = f_xi
    else:
        c_0 = 1.0 / expected_lifetime
        killing_rate = (c_0 * c) / (luminance(f_x))
        t1 = np.random.exponential(1.0)
        t2 = np.random.exponential(1.0 / killing_rate)
        if t1 < t2:
            ti = t1
            # sample from local state transition
            y = mutation(x, radius, dimension)
            f_y = perturbation(x, f_x, y, reference)
            # calculate acceptance
            a = acceptance(luminance(f_x), luminance(f_y))
        else:
            ti = t2
            # sample from global state transition
            y = spy.float2(np.random.uniform(0, dimension.x), np.random.uniform(0, dimension.y))
            f_y = sample(y, reference)
            a = 1.0
        t += ti
        # splat color
        x_color = (b / n) * ti * f_x / luminance(f_x)
        accumulate(pixels, x, x_color, spp)
        # accept?
        if np.random.uniform(0, 1) <= a:
            x = y
            f_x = f_y
    # update the denominator per 1000 step for progressive display (for offline -> divide the expected total mutation count)
    if step % interval == 0 and n < t:
        pixels *= (n / t)
        n = t
        pixels[:, :, 3] = 1.0
    # display the current framebuffer
    if step % update == 0:
        app.direct_display(pixels)
    # update step
    step += 1
