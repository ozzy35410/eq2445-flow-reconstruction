"""Analytical references and loss decompositions; NumPy, no training runtime."""
import math
import numpy as np


def gaussian_posterior(y, sigma):
    if sigma <= 0: raise ValueError('Positive sigma required')
    return np.asarray(y)/(1+sigma*sigma), sigma*sigma/(1+sigma*sigma)


def mixture_posterior(y, sigma):
    """Prior .5*N(-.7,.04)+.5*N(.7,.04); observation x+sigma*eta."""
    y = np.asarray(y, dtype=np.float64)[..., None]
    means = np.array([-.7, .7]); var = .04
    logw = -.5*(y-means)**2/(var+np.asarray(sigma)[..., None]**2)
    logw -= logw.max(axis=-1, keepdims=True)
    weights = np.exp(logw); weights /= weights.sum(axis=-1, keepdims=True)
    post_var = var*np.asarray(sigma)**2/(var+np.asarray(sigma)**2)
    post_mean = (np.asarray(sigma)[..., None]**2*means+var*y)/(var+np.asarray(sigma)[..., None]**2)
    return weights, post_mean, post_var


def normal_cdf(x):
    a = np.asarray(x, dtype=np.float64)
    return np.vectorize(lambda z: .5*(1+math.erf(float(z)/math.sqrt(2))), otypes=[float])(a)


def mixture_cdf(x, y, sigma):
    w, m, v = mixture_posterior(y, sigma)
    return (w*normal_cdf((np.asarray(x)[..., None]-m)/np.sqrt(v)[..., None])).sum(axis=-1)


def crps(samples, truth):
    a = np.sort(np.asarray(samples), axis=-1); n = a.shape[-1]
    return np.mean(np.abs(a-np.asarray(truth)[..., None]), axis=-1) - np.sum((2*np.arange(1,n+1)-n-1)*a, axis=-1)/(n*n)


def decomposition(clean, draws):
    clean, draws = np.asarray(clean, dtype=np.float64), np.asarray(draws, dtype=np.float64)
    mean = draws.mean(axis=0)
    average_error = float(np.mean((draws-clean)**2))
    mean_error = float(np.mean((mean-clean)**2))
    variation = float(np.mean((draws-mean)**2))
    return dict(mean_individual_mse=average_error, mean_image_mse=mean_error,
                sample_variation=variation, identity_residual=average_error-mean_error-variation)


def gaussian_velocity(u, t, y, sigma):
    mean, var = gaussian_posterior(y, sigma)
    vt = (1-t)**2+t*t*var
    return mean+(t*var-(1-t))/vt*(np.asarray(u)-t*mean)


def analytic_reference():
    rows = []
    for sigma in (.05,.2,.4,1.):
        mean,var = gaussian_posterior(.4,sigma)
        for steps in (1,2,4,8,16,32,128,1024):
            a,b = 1.,0.
            for k in range(steps):
                t=k/steps; vt=(1-t)**2+t*t*var
                slope=(t*var-(1-t))/vt
                b += (mean+slope*(b-t*mean))/steps
                a += slope*a/steps
            rows.append(dict(sigma=sigma,method='euler',steps=steps,mean=float(b),
                mean_error=float((b-mean)**2),output_variance=float(a*a),
                true_mean=float(mean),true_variance=float(var),
                expected_single_sample_mse=float(var+(b-mean)**2+a*a),
                expected_mean16_mse=float(var+(b-mean)**2+a*a/16)))
    return dict(scope='Exact Gaussian prior/likelihood and exact marginal field; analytical illustration, not image-model evidence',
                rows=rows, source_scale_example=[dict(tau=t,raw_sensitivity=.2/t,normalised_sensitivity=.2) for t in (.03,.1,.3)],
                final_test_used=False)
