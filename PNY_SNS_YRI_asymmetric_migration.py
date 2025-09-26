import sys
import numpy as np
import nlopt
import dadi

def popgrow_split_asmigPNYSNS_YRIfraction_RecAll_splitfraction_BottlePNYSNS(params, ns, pts):
    nuGrow, nuYRI, nuPNY, nuSNS, nuYRI0, nuRec, TGrow, TYRIBoth, TPNYSNS, s, mPNYSNS, mSNSPNY  = params
    
# Parameter information: nuGrow = Initial population growth, 
# nuYRI = Effective population size of YRI, nuPNY = Effective population size of PNY, nuSNS = Effective population size of SNS,
# nuYRI0 = split fraction for YRI after first split (first split = split between YRI, and the ancestral population of PNY and SNS),
# nuRec = Effective population size of the ancestor of PNY and SNS just before the second split (second split = split between PNY and SNS),
# TGrow = Time for initial population growth, TYRIBoth = Time between the 1st and 2nd split, TPNYSNS = Time passed after the second split,
# s = split fraction for PNY after second split, mPNYSNS = migration rate to PNY from SNS after second split, mSNSPNY = migration rate to SNS from PNY after second split.
    xx = dadi.Numerics.default_grid(pts)

    phi = dadi.PhiManip.phi_1D(xx)
    phi = dadi.Integration.one_pop(phi, xx, TGrow, nuGrow)
    
    phi = dadi.PhiManip.phi_1D_to_2D(xx, phi)
    
    nuRec_func = lambda t : (1-nuYRI0) * nuGrow * (nuRec/((1-nuYRI0)*nuGrow)) ** (t/TYRIBoth)
    nuYRI_func= lambda t : nuYRI0 * nuGrow * (nuYRI/(nuYRI0*nuGrow)) ** (t/(TYRIBoth+TPNYSNS))
    
    phi = dadi.Integration.two_pops(phi, xx, TYRIBoth, nu1=nuYRI_func, nu2=nuRec_func)
    
    phi = dadi.PhiManip.phi_2D_to_3D_split_2(xx, phi)
    
    nuPNY_func = lambda t : s * nuRec * (nuPNY/(s*nuRec)) ** (t/TPNYSNS)
    nuSNS_func = lambda t : (1-s) * nuRec * (nuSNS/((1-s)*nuRec)) ** (t/TPNYSNS)
    
    nuYRI0=nuYRI_func(TYRIBoth)
    
    nuYRI_func= lambda t : (nuYRI0) * (nuYRI/nuYRI0) ** (t/TPNYSNS)
    
    phi = dadi.Integration.three_pops(phi, xx, TPNYSNS, nu1 = nuYRI_func, nu2 = nuPNY_func, nu3 = nuSNS_func,
                                      m12 = 0, m21 = 0, m13 = 0, m31 = 0, m23 = mPNYSNS, m32 = mSNSPNY)
    
    fs = dadi.Spectrum.from_phi(phi, ns, (xx, xx, xx))
    return fs
    
# Load the data
data = dadi.Spectrum.from_file('YRI.PNY.SNS.unrelated.fulldata.folded.fs')
ns = data.sample_sizes

# These are the grid point settings will use for extrapolation.
pts_l = [80,90,100]

func = popgrow_split_asmigPNYSNS_YRIfraction_RecAll_splitfraction_BottlePNYSNS

# Make the extrapolating version of our demographic model function.
func_ex = dadi.Numerics.make_extrap_log_func(func)  

def main():
	# Parameters are: (nuGrow, nuYRI, nuPNY, nuSNS, nuYRI0, nuRec, TGrow, TYRIBoth, TPNYSNS, s, mPNYSNS, mSNSPNY)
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
