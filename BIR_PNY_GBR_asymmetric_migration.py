import sys
import numpy as np
import nlopt
import dadi

def popgrow_split_asmigBIRPNY_GBRfraction_RecAll_splitfraction_BottleBIRPNY(params, ns, pts):
    nuGrow, nuGBR, nuBIR, nuPNY, nuGBR0, nuRec, TGrow, TGBRBoth, TBIRPNY, s, mBIRPNY, mPNYBIR  = params
    
# Parameter information: nuGrow = Initial population growth, 
# nuGBR = Effective population size of GBR, nuBIR = Effective population size of BIR, nuPNY = Effective population size of PNY,
# nuGBR0 = split fraction for GBR after first split (first split = split between GBR, and the ancestral population of BIR and PNY),
# nuRec = Effective population size of the ancestor of BIR and PNY just before the second split (second split = split between BIR and PNY),
# TGrow = Time for initial population growth, TGBRBoth = Time between the 1st and 2nd split, TBIRPNY = Time passed after the second split,
# s = split fraction for BIR after second split, mBIRPNY = migration rate to BIR from PNY after second split, mPNYBIR = migration rate to PNY from BIR after second split.
    xx = dadi.Numerics.default_grid(pts)

    phi = dadi.PhiManip.phi_1D(xx)
    phi = dadi.Integration.one_pop(phi, xx, TGrow, nuGrow)
    
    phi = dadi.PhiManip.phi_1D_to_2D(xx, phi)
    
    nuRec_func = lambda t : (1-nuGBR0) * nuGrow * (nuRec/((1-nuGBR0)*nuGrow)) ** (t/TGBRBoth)
    nuGBR_func= lambda t : nuGBR0 * nuGrow * (nuGBR/(nuGBR0*nuGrow)) ** (t/(TGBRBoth+TBIRPNY))
    
    phi = dadi.Integration.two_pops(phi, xx, TGBRBoth, nu1=nuGBR_func, nu2=nuRec_func)
    
    phi = dadi.PhiManip.phi_2D_to_3D_split_2(xx, phi)
    
    nuBIR_func = lambda t : s * nuRec * (nuBIR/(s*nuRec)) ** (t/TBIRPNY)
    nuPNY_func = lambda t : (1-s) * nuRec * (nuPNY/((1-s)*nuRec)) ** (t/TBIRPNY)
    
    nuGBR0=nuGBR_func(TGBRBoth)
    
    nuGBR_func= lambda t : (nuGBR0) * (nuGBR/nuGBR0) ** (t/TBIRPNY)
    
    phi = dadi.Integration.three_pops(phi, xx, TBIRPNY, nu1 = nuGBR_func, nu2 = nuBIR_func, nu3 = nuPNY_func,
                                      m12 = 0, m21 = 0, m13 = 0, m31 = 0, m23 = mBIRPNY, m32 = mPNYBIR)
    
    fs = dadi.Spectrum.from_phi(phi, ns, (xx, xx, xx))
    return fs
    
# Load the data
data = dadi.Spectrum.from_file('GBR.BIR.PNY.unrelated.fulldata.folded.fs')
ns = data.sample_sizes

# These are the grid point settings will use for extrapolation.
pts_l = [80,90,100]

func = popgrow_split_asmigBIRPNY_GBRfraction_RecAll_splitfraction_BottleBIRPNY

# Make the extrapolating version of our demographic model function.
func_ex = dadi.Numerics.make_extrap_log_func(func)  

def main():
	# Parameters are: (nuGrow, nuGBR, nuBIR, nuPNY, nuGBR0, nuRec, TGrow, TGBRBoth, TBIRPNY, s, mBIRPNY, mPNYBIR)
	upper_bound = [1000, 1000, 1000, 1000, 1, 1000,    10, 3, 3,   1,    50, 50]
	lower_bound = [1e-3, 1e-3, 1e-3, 1e-3, 0, 1e-3,     0, 0, 0,   0,     0, 0]
	    
	# This is from arguments passed by user.
	# Example p0 = [1,1,1,1,0.5,1,  0.2,0.2,0.2,  0.5,  2,2]

	p0_char = sys.argv[1:13]
	p0=[float(s) for s in p0_char]

	iteration=sys.argv[13]  

	# Perturb our parameters before optimization. This does so by taking each
	# parameter a up to a factor of two up or down.
	p0 = dadi.Misc.perturb_params(p0, fold=1, upper_bound=upper_bound,
		                      lower_bound=lower_bound)

	print(p0)
	print("Iteration=" + iteration)
	print('Beginning optimization ************************************************')

	popt = dadi.Inference.optimize_log(p0, data, func_ex, pts_l, 
		                  lower_bound=lower_bound,
		                  upper_bound=upper_bound,
		                  verbose=len(p0), maxiter=100)
		                  
	print('Finshed optimization **************************************************')
	
if __name__=="__main__":
	main()
