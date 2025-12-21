import os
import numpy as np 
import ROOT
input_dir = f"/home/master/Desktop/443experiments/FH/SY"

input_files = [
    f for f in os.listdir(input_dir)
    if f.endswith(".txt") and os.path.isfile(os.path.join(input_dir, f))
]
os.makedirs("modified_datasets", exist_ok=True)
for filename in input_files:
    input_path = os.path.join(input_dir, filename)
    output_path = os.path.join("modified_datasets", filename)

    with open(input_path, "r") as infile, open(output_path, "w") as outfile:
        
        for _ in range(3):
            next(infile)
        
        for line in infile:
            columns = line.strip().split()
            
            outfile.write(f"{columns[0]}\t{columns[1]}\t0.1\t0.01\n") #[xsxy,y,sy]

    print(f"Processed: {input_path} → {output_path}")

# --- CONFIGURATION ---
input_dir = "/home/master/Desktop/443experiments/FH/modified_datasets"
# ---------------------

ROOT.gROOT.SetBatch(True) 
ROOT.gStyle.SetOptStat(0) 
ROOT.gStyle.SetOptFit(0)

input_files = [
    f for f in os.listdir(input_dir)
    if f.endswith(".txt")
]

values = {}
errors = {}

for filename in input_files:
    file_path = os.path.join(input_dir, filename)
    
    # 1. Read Data
    data = np.loadtxt(file_path)
    x = data[:, 0].astype(float)
    y = data[:, 1].astype(float)
    ex = data[:, 2].astype(float) 
    ey = data[:, 3].astype(float)
   
    mygraph = ROOT.TGraphErrors(len(x), x, y, ex, ey)
    
    c1 = ROOT.TCanvas(f"c1_{filename[:-4]}", f"Canvas for {filename}", 1200, 900)
    mygraph.SetTitle(filename[:-4])
    mygraph.Draw("AP")
    
    values[filename[:-4]] = []
    errors[filename[:-4]] = []
    
    legend = ROOT.TLegend(0, 0.72, 0.62, 0.88)  # (x1, y1, x2, y2)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)

    # Fit Loop
    for j in range(4):
        fit_name = f"gauss_fit_{j}_{filename[:-4]}"
        
        # Ranges
        xmin = 28 + 18 * j
        xmax = 38 + 18 * j
        
        # Get data slice for dynamic initialization
        mask = (x >= xmin) & (x <= xmax)
        y_slice = y[mask]
        
        if len(y_slice) == 0: 
            continue
            
        real_peak_height = np.max(y_slice)
        real_peak_pos = (xmin + xmax) / 2
        
        gauss_fit = ROOT.TF1(fit_name, "[0]*TMath::Gaus(x,[1],[2])", xmin, xmax)
        
        gauss_fit.SetParameters(real_peak_height, real_peak_pos, 0.5)
        
        gauss_fit.SetParLimits(0, 0, 100) 
        gauss_fit.SetParLimits(2, 0.5, 5.0) 
        
        gauss_fit.SetLineWidth(3)
        gauss_fit.SetLineColor(ROOT.kRed)
        
        mygraph.Fit(gauss_fit, "R+")
        
        fitted_func = mygraph.GetFunction(fit_name)
        if fitted_func:
            fitted_func.Draw("SAME")
        mean = gauss_fit.GetParameter(1)
        error = gauss_fit.GetParError(1)
        values[filename[:-4]].append(mean)
        errors[filename[:-4]].append(error)
        
        legend.AddEntry("", f"Fit {j+1}: $\lambda$ = {mean:.2f} $\pm$ {error:.2e}", "n")

    legend.Draw()
    
    mygraph.GetXaxis().SetTitle("U2 accelerating potential (Volts)")
    mygraph.GetYaxis().SetTitle("Anode current (nA)")
    mygraph.GetXaxis().SetLimits(0, 100)
    mygraph.SetMinimum(-0.5)
    mygraph.SetMaximum(40)

    c1.Update()
    c1.SaveAs(f"{filename[:-4]}_fit.png")
    del c1, mygraph
print("Processing complete.")
print(f"Tail values for {filename[:-4]}:", values[filename[:-4]])
print(f"Tail value errors for {filename[:-4]}:", errors[filename[:-4]])

intervals = {}
interval_errors = {}
for k in values:
    print(k)
    intervals[k]=[]
    interval_errors[k]=[]
    for i in range(len(values[k]) - 1):
        p1_a = values[k][i]
        p1_b = values[k][i + 1]
        err_a = errors[k][i]
        err_b = errors[k][i + 1]

        if p1_a is not None and p1_b is not None:
            delta = p1_b - p1_a
            delta_err = (err_a**2 + err_b**2)**0.5
        else:
            delta = None
            delta_err = None

        intervals[k].append(delta)
        interval_errors[k].append(delta_err)

    print("Intervals between means:", intervals[k])
    print("Uncertainties of intervals:", interval_errors[k])

inter=[]
err_inter=[]
for k in intervals:
    for x in intervals[k]:
        inter.append(x)    
for k in interval_errors:
    for x in interval_errors[k]:
        err_inter.append(x)    

#print(f"combined intervals:{inter}")
#print(f"combined errors:{err_inter}")    

weights = [1 / err**2 for err in err_inter]
weighted_avg = np.average(inter, weights=weights)
weighted_avg_error = (1 / sum(weights))**0.5
print((float(weighted_avg)))
print(weighted_avg_error)

print("Weighted average of intervals:", weighted_avg)
print("Uncertainty of the weighted average:", weighted_avg_error)

final_values = inter
final_errors = err_inter
ROOT.gStyle.SetOptStat(1)  
ROOT.gStyle.SetOptFit(1)   
c1 = ROOT.TCanvas("c1", "Histogram of Final Values", 1000, 800)
data_min = min(final_values)
data_max = max(final_values)
padding = 1.0  


hist_min = data_min - padding
hist_max = data_max + padding
hist = ROOT.TH1F("hist", "Distribution of First Excitation Energy Findings;First Excitation Energy (eV);Counts (weighted)", 20, hist_min, hist_max)

for i in range(len(final_values)):
    hist.Fill(final_values[i], (1/final_errors[i])**2)
hist.Sumw2()
gauss_fit = ROOT.TF1("gauss_fit", "gaus", 5, 20)
gauss_fit.SetLineColor(ROOT.kRed)
gauss_fit.SetLineWidth(3)

hist.Fit(gauss_fit, "R+") 

mu = gauss_fit.GetParameter(1)          # The Average
sigma = gauss_fit.GetParameter(2)       # The Spread (Standard Deviation)
mu_err = gauss_fit.GetParError(1)       # The Uncertainty of the Average

print(f"Final Result: {mu:.4f} +/- {mu_err:.4f} eV")
print(f"Data Spread (Sigma): {sigma:.4f} eV")

ROOT.TGaxis.SetMaxDigits(3)
hist.Draw()
c1.Update()
stat_box = hist.GetListOfFunctions().FindObject("stats")

if stat_box:
    stat_box.SetX1NDC(0.15)  # Left edge
    stat_box.SetX2NDC(0.5)  # Right edge
    stat_box.SetY1NDC(0.60)  # Bottom edge 
    stat_box.SetY2NDC(0.90)  # Top edge

c1.Modified()
c1.SaveAs("final_intervals_histogram.png")