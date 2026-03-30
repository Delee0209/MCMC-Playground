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
app = App(title = 'Path Tracing', width = width, height = height, gui = False)
# setup framebuffer
pixels = np.zeros((height, width, 4), dtype = np.float32)
pixels[:, :, 3] = 1.0
spp = np.zeros((height, width), dtype = np.float32)

step = 0
base = width * height
x = spy.float2()
update = 1000

while(app.process_event()):
    x = spy.float2(int(step / width), step % width)
    x_color = stablize(sample(x, reference))
    average(pixels, x, x_color, spp)
    if step % update == 0:
        app.direct_display(pixels)
    step = (step + 1) % base