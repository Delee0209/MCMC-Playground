import slangpy as spy
import numpy as np

def ref(x, reference):
    loc = spy.int2(int(x.x), int(x.y))
    color = spy.float3(reference[loc.x][loc.y][0],
                       reference[loc.x][loc.y][1],
                       reference[loc.x][loc.y][2])
    return color

def sample(x, reference): # fake path sampling function
    valid = luminance(ref(x, reference))
    loc = spy.int2(int(x.x), int(x.y))
    color = spy.float3(0.0) # with 0.1 chance to fail
    if np.random.uniform(0, 1) < valid: # sampled with exponential distribution to make sure image still converge back to the reference
        color = spy.float3(np.random.exponential(reference[loc.x][loc.y][0]),
                           np.random.exponential(reference[loc.x][loc.y][1]),
                           np.random.exponential(reference[loc.x][loc.y][2]))
        color /= valid # make up for the energy loss with the failed path, similar to russian roulette
    return color

def bound(x, upper, lower): # function make sure mutation still within image boundary (reflect back exceeding part)
    if x >= upper:
        x = upper - x + upper
    elif x < lower:
        x = lower - x + lower
    return x

def mutation(x, scale, dimension): # small jitter in pixel location to simulate path perturbation
    offset = x + spy.float2(np.random.normal(0, scale), np.random.normal(0, scale))
    proposal = spy.float2(bound(offset.x, dimension.x, 0), bound(offset.y, dimension.y, 0))
    return proposal

def shift(x, f_x, y, reference): # shifting the brightness with slight perturbation
    valid, margin = 0.95, 0.8
    f_y = spy.float3(0.0)
    if np.random.uniform(0, 1) < valid:
        offset = spy.float3(min(max(margin, np.random.normal(1, 0.1)), 2.0 - margin),
                            min(max(margin, np.random.normal(1, 0.1)), 2.0 - margin),
                            min(max(margin, np.random.normal(1, 0.1)), 2.0 - margin))
        scalar = (f_x / ref(x, reference)) * offset
        f_y = ref(y, reference) * scalar
    return f_y

def perturbation(x, f_x, y, reference): # handling color for mutated sampled
    f_y = spy.float3()
    path = max(np.random.uniform(0, 1), min(1.0, 1.0 / spy.math.length(y - x)))
    if path < np.random.uniform(0, 1): # shifting the contribution
        f_y = shift(x, f_x, y, reference)
    else:
        f_y = sample(y, reference)
    return f_y 

def acceptance(f_x, f_y): # acceptance unction for x -> y
    if f_x == 0.0:
        return 1.0
    else:
        return min(1.0, f_y / f_x)
    
def delayed_acceptance(x, y, z, f_x, f_y, f_z, scale):
    nominator = transition(z, y, scale) * (1.0 - acceptance(f_z, f_y))
    denominator = transition(x, y, scale) * (1.0 - acceptance(f_x, f_y))
    if denominator == 0.0:
        return 1.0
    else:
        return min(1.0, nominator / denominator)

def luminance(color):
    return max(0.2125 * color.x + 0.7154 * color.y + 0.0721 * color.z, 1e-5)

def streaming_average(cur, next, n):
    return cur + (next - cur) / (n + 1)

def write(storage, x, color, spp):
    loc = spy.int2(int(x.x), int(x.y))
    storage[loc.x][loc.y][0] = color.x
    storage[loc.x][loc.y][1] = color.y
    storage[loc.x][loc.y][2] = color.z
    spp[loc.x][loc.y] = 1

def accumulate(storage, x, color, spp):
    loc = spy.int2(int(x.x), int(x.y))
    storage[loc.x][loc.y][0] += color.x
    storage[loc.x][loc.y][1] += color.y
    storage[loc.x][loc.y][2] += color.z
    spp[loc.x][loc.y] += 1

def average(storage, x, color, spp):
    loc = spy.int2(int(x.x), int(x.y))
    storage[loc.x][loc.y][0] = streaming_average(storage[loc.x][loc.y][0], color.x, spp[loc.x][loc.y])
    storage[loc.x][loc.y][1] = streaming_average(storage[loc.x][loc.y][1], color.y, spp[loc.x][loc.y])
    storage[loc.x][loc.y][2] = streaming_average(storage[loc.x][loc.y][2], color.z, spp[loc.x][loc.y])
    spp[loc.x][loc.y] += 1

def set_spp(x, n, spp):
    loc = spy.int2(int(x.x), int(x.y))
    spp[loc.x][loc.y] = n

def stablize(color):
    if spy.math.any(spy.math.isnan(color)) or spy.math.any(spy.math.isinf(color)):
        return spy.float3(0)
    else:
        return color

def normal_pdf(x, mu, sigma):
    return float((1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (pow((x - mu) / sigma, 2.0))))

def transition(x, y, scale):
    diff = y - x
    return normal_pdf(diff.x, 0, scale) * normal_pdf(diff.y, 0, scale)