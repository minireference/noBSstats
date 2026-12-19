Datasets
========

This folder contains the datasets used for the examples,
exercises, and problem in the **No Bullshit Guide to Statistics**.

The files are stored in `CSV` format,
which you can load using the pandas function `pd.read_csv()`.



## Introductory datasets

### Players

- `players.csv`: 12 observations of 7 variables from a computer game
- `players_full.csv`: includes the confounding variable `jobstatus`



### Minimal

- `minimal.csv`: used in Appendix D: Introduction to Pandas
- `raw/minimal.csv`: used as an example of data cleaning of missing values



## Main datasets

These are the datasets used in examples and explanations throughout the book.


### Dataset 1: Apples weights

 - `apples.csv`



### Dataset 2: Electricity prices

- `eprices.csv`
- `raw/epriceswide.csv`

- columns:
  - `loc`: location of the charging station
  - `price`: observed price


### Dataset 3: Student scores 

- Dataset: [`students.csv`](./students.csv)
- Description: This dataset consists of student activity obtained from an online learning platform.
  A science teacher has collected data to compare the effectiveness of educational video materials delivered in one of two formats:
  a new model for teaching the material in the form of a `debate` and discussions
  vs. a more traditional `lecture` format where the teacher states facts and provides explanations.
  This [youtube video](https://www.youtube.com/watch?v=eVtCO84MDj8) explains the motivation behind this experiment.
- Format: A CSV file with 15 rows and 5 columns:
  - `student_ID` (numeric): unique identifier for each student.
  - `background` (categorical): the student's academic background.
    This variable can take on one of three possible values: `science`, `business`, and `arts`,
    depending on the student's academic background (which faculty they are enrolled in).
  - `curriculum` (categorical): which of the two different video options did student use.
    Students were randomly assigned to one of the two variants of the course: `lecture` or `debate`.
  - `effort` (numeric): total time in hours spent on the platform.
  - `score` (numeric): combined score out of 100 calculated from all the assessment items (quizzes)
    that the student completed during the course.
- Mode of data collection: Extracted from LMS database.
- Source: Caroline Smith (experimental data)




### Dataset 4: Kombucha volumes

 - `kombucha.csv`
 - `kombuchapop.csv`



### Dataset 5: Doctors sleep study
- Dataset: [``doctors.csv`](./`doctors.csv)
- Description: 
- Format: CSV file that contain 156 and 9 variables:
  - `permit`: a unique identifier for each doctor
  - `loc`: location where the doctor lives (`rur` = rural or `urb` = urban)
  - `work`: workplace type (`hos`pital, `cli`nic, or `eld`erly home)
  - `hours`: number of work hours per week
  - `caf`: caffeine consumption (cups per week)
  - `alc`: alcohol consumption (standard drinks per week)
  - `weed`: marijuana consumption (grams per week)
  - `exrc`: exercise (hours per week)
  - `score`: the sleep score (out of 100)
- Source:
  - Synthetic data



### IQ scores
- Dataset: [`iqs.csv`](./iqs.csv)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `id`
- Source:



### IQ score comparison
- Dataset: [`iqs2.csv`](./iqs2.csv)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `id`
- Source:







### Dataset 6: Website A/B test

- Dataset: [`visitors.csv`](./visitors.csv)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `version` (categorical) which is either B = baseline or A = alternative
  - `bought` (boolean) whether visitor bought something or not
- Source:







## Real-world datasets

### Forced expiratory volume (FEV) dataset

- Dataset: [`smokefev.csv`](./smokefev.csv)
- Description: Sample of 654 youths, aged 3 to 19, in the area of East Boston
  during middle to late 1970's. Interest concerns the relationship
  between smoking and FEV. Since the study is necessarily
  observational, statistical adjustment via regression models
  clarifies the relationship.
- Format: A CSV file with 654 observations and 5 variables:
  - `age`: positive integer (years)
  - `fev`: continuous measure (liters)
  - `height`: continuous measure (inches)
  - `sex`: categorical (Female coded `F`, Male coded `M`)
  - `smoke`: categorical (Nonsmoker coded `NS`, Smoker coded `SM`)
- Source: Rosner, B. (1999), Fundamentals of Biostatistics, 5th Ed., Pacific Grove, CA: Duxbury

<!--
# # Original data source
# smokefev_raw = pd.read_fwf("http://jse.amstat.org/datasets/fev.dat.txt",
#                        colspecs=[(0,3),(4,10),(11,15), (18,19),(24,25)],
#                        names=["age", "fev", "height", "sex", "smoke"])
# smokefev_raw["sex"] = smokefev_raw["sex"].replace({0:"F", 1:"M"})
# smokefev_raw["smoke"] = smokefev_raw["smoke"].replace({0:"NS", 1:"SM"})
# smokefev_raw.to_csv("../datasets/smokefev.csv", index=False)
-->


### Lalonde

An experiment whether training increases income.
- Dataset: [`lalonde.csv`](./lalonde.csv)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `id`
- Source:



### Howell

- Datasets: [`howell30.csv`](./howell30.csv)
- Description: Demographic data from Kalahari !Kung San people of Botswana collected by Nancy Howell.
  The dataset `howell30.csv` is a subset of the data that selects individuals under the age of 30.
- Format: CSV file that contain 298 observations and 5 variables:
  - `caseid`: unique identifier 
  - `sex`: sex `M` or `F`
  - `age`: age in years
  - `height`: height in cm
  - `weight`: weight in kilograms
- Source:
  - The raw source file [`All_17996.xls`](https://tspace.library.utoronto.ca/handle/1807/17996)
    was obtained from the https://hdl.handle.net/1807/17996
  - I filtered the data to select only individuals of age 30 or less
    using the code in the notebook [`howell30_gen.ipynb`](https://github.com/minireference/noBSstats/blob/main/data_generation/howell30_gen.ipynb).




### Radon

- Dataset: [`radon.csv`](./radon.csv)
- Description: Radon measurements of 919 homes in 85 Minnesota counties.
- Format: A CSV file with 919 observations and 6 variables:
  - `idnum`: unique identifier from each house.
  - `state`: `MN` constant for all observations.
  - `county`: county name (this is the grouping variable).
  - `floor`: where the radon measurement was taken: `basement` or `ground` floor
  - `log_radon`: Radon measurement (in log pCi/L, i.e., log picoCurie per liter)
  - `log_uranium`: Average county-level soil uranium content.
- Source:
  - Gelman, A. and Hill, J. (2007) Data analysis using regression and multilevel/hierarchical models. Cambridge University Press. 
  - Price, P. N., Nero, A. V. and Gelman, A. (1996) Bayesian prediction of mean indoor radon concentrations for Minnesota counties. Health Physics. 71(6), 922–936.






## Problems datasets



### Mortality

TODO: generate this dataset

- Datasets: [`mortality.csv`](./mortality.csv)
- Description: Simulated data of lifetimes to use in Problem {problem:empirical-dist-mortality}
   to estimate life expectancy and conditional life expectancy given a certain age.
- Format: CSV file that contain n observations and k variables:
  - `id`:
  - `sex`: `M` of `F`
  - `born`:
  - `died`:
  - `lifetime`: lifetime in years
  - `nkids`
  - `ncibligs`
  - `edulvl`
  - `occupation`: 
  - `mstatus`: marital status, one of `never married`, `married`, `divorced`,  `widowed`
- Source:
  - Synthetic data
- Use cases: ch2 problem to calculate life expectancy + conditional life expectancy






### Test marks

- Dataset: [`markswide.csv`](./markswide.csv)
- Description: A toy dataset in wide format.
- Format: CSV file in wide format that has 7 rows and observations from 3 variables:
  - `student_ID`: unique identifier for the student
  - `name`: student name
  - `test1`: the marks from the first test
  - `test2`: the marks from the second test
  - `test3`: the marks from the third test
- Source: Synthetic data created by the author.
- Use case: Practice using the `.melt()` method to convert to long form (tidy data).



### Grades

TODO: generate this dataset

- Datasets: [`grades.csv`](./grades.csv)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `hours` = number of hours student spent studying
  - `grade` = 
  - `tutor` = 0 or 1  
  - `sup` = amount of support (hours) -- computed from tutor
  - `mem` = second confounder
  - `M` = mediator
  - `C` = collider



### Medical trial

TODO: generate this dataset

- Datasets: [`medtrial.csv`](./medtrial.csv)
- Description: TODO
- Format: CSV file that contain n observations and k variables:
  - `id`
  - `age`
  - `sex`
  - `pre` = pretest 
  - `treat`: =1 hypertension medication; treat=0
  - `sev`: = severity (SBP) 
- Source: Synthetic dataset
- Use cases:
  - computed columns https://chatgpt.com/c/69b1b782-3600-8327-a844-6e92c94e2214 
  - classify into stages https://www.mayoclinic.org/diseases-conditions/high-blood-pressure/in-depth/blood-pressure/art-20050982 



### Blood pressure datasets

- Datasets: [`bpwide.csv`](./bpwide.csv) and [`bplong.csv`](./bplong.csv)
- Description: Fictional blood-pressure data provided in "wide format" and "long format"
- Format: CSV file that contain 240 observations and 5 variables:
  - `patient`: patient id
  - `sex`: patient sex
  - `agegrp`: age group
  - `when`: when the blood was taken
  - `bp`: blood pressure measurement
- Source:
  - Data files [`bpwide.dta`](http://www.stata-press.com/data/r9/bpwide.dta)
    and [`bplong.dta`](http://www.stata-press.com/data/r9/bplong.dta)
    are provided as part of the [Stata User's Guide](https://www.stata-press.com/data/r9/u.html).
  - Use cases
    - convert from `bpwide` to `bplong`
    - Paired t-test exercise in Sec 3.7



## Raw datasets

The subdirectory `raw/` contains "raw" data files that need data cleanup and transformations,
and are used as part of the exercises in the Pandas tutorial (Appendix D).

- `raw/minimal.csv`


## Data file formats datasets

The subdirectory `formats/` contains examples of clean data in various file formats like.

- `formats/minimal.tsv`: TSV
- `formats/minimal.xlsx`: Microsoft Excel file
- `formats/minimal.ods`: OpenDocument spreadsheet
- `formats/minimal.json`: JSON
- `formats/minimal.html`: HTML table
- `formats/minimal.xml`: XML
- `formats/minimal.sqlite`: SQLite3 database
- `formats/students_meta.csv`: the students dataset with extra metadata rows at the top




### Old Faithful

Old Faithful is a geyser in the Yellowstone National Park in Wyoming, USA.
It erupts every 35 to 120 minutes for 1 to 5 minutes.
This dataset records duration of the eruption and the waiting time between eruptions.

- Datasets: [`faithful.csv`](./faithful.csv)
- Description: 
- Format: CSV file that contain 272 observations and 2 variables:
  - `duration`: how long the eruption lasts in minutes
  - `waiting`: time until the next eruption in minutes
- Source:
  - https://plotnine.org/reference/faithful.html
  - Härdle, W. (1991) Smoothing Techniques with Implementation in S. New York: Springer.
  - https://yellowstone.net/geysers/old-faithful/




## Datasets used in exercises


### Asthma
- Dataset: [`asthma.csv`](./asthma.csv)
- Description: count of asthma attacks that a group of patients
- Format: CSV file that contain 120 observations and 4 variables:
  - `gender`: gender of the patient (`male` or `female`)
  - `res_inf`: does the patient experience recurrent respiratory infections (`yes` or `no`)
  - `ghq12`: General Health Questionnaire 12 (GHQ-12) score of psychological well being (ranges from 0 to 36)
  - `attack`: number of asthma attacks per year (count)
- Source:
  - https://github.com/drkamarul/multivar_data_analysis/blob/main/data/asthma.csv
  - See also https://bookdown.org/drki_musa/dataanalysis/poisson-regression.html 
- Use cases:
  - Exercise in Section 4.6


### Admissions (binary decision)

- Dataset: [`binary.csv`](./binary.csv)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `id`
- Source:


### Honors class

- Dataset: [`honors.csv`](./honors.csv)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `id`
- Source:


### Titanic

- Dataset: [`titanic.csv`](./titanic.csv)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `id`
- Source:





### Job satisfaction

- Dataset: [`jobsatisfaction.csv`](./jobsatisfaction.csv)
- Description: Contains the job satisfaction score organized by gender and education level.
- Format: CSV file that contain 58 observations and 3 variables:

- Source:
  - https://github.com/kassambara/datarium



### Marketing 

- Dataset: [`marketing.csv`](./marketing.csv)
- Description: The impact of three advertising medias (youtube, facebook, and newspaper) on weekly sales.
    The data was collected from the past 200 weeks.
- Format: CSV file that contain 200 observations of 4 variables:
  - `youtube`: money spent on youtube ads
  - `facebook`: money spent on facebook ads
  - `newspaper`: money spent on newspaper ads
  - `sales`: sales in thousands of dollars.
- Source:
  - https://github.com/kassambara/datarium
    See [this page](https://www.datanovia.com/learn/biostatistics/regression/multiple-linear-regression-in-r) for the analysis.
- Use cases:
  - Exercises in Sec 4.1 and Sec 4.2




### GCSE 

- Datasets: [`gcsemv.csv`](./gcsemv.csv)
- Description: 1523 student records from 73 schools. 
- Notes:
  - Gender F=899, M=624.
  - Student alone is not unique (575 distinct codes); school + student is unique.
  - School sizes range 1–83, with 9 schools below 5.
- Format: CSV file that contain n observations and k variables:
  - `??`
- Source:




### Coin tosses

- Dataset: [`ctosses.csv`](./ctosses.csv)
- Description: Data used to illustrate Bayesian inference
- Format: CSV file that contain n observations and k variables:
  - `id`
- Source:



## Datasets used in causal inference examples

The following datasets are taken from examples 1 through 4
from the paper [Why We Should Teach Causal Inference: Examples in Linear Regression With Simulated Data](https://www.tandfonline.com/doi/full/10.1080/10691898.2020.1752859).
The variable names have been shortened, but the numbers come out the same.


### Example 1: learning to understanding pipe 

- Dataset: [`learning1.csv`](./learning1.csv)
- Description: Synthetic data in which learning increases knowing, which in turn increases understanding.
- Format: CSV file that contain 1000 observations and 3 variables:
  - `learn`:
  - `know`:
  - `undstd`:
- Source:
  - [Why We Should Teach Causal Inference: Examples in Linear Regression With Simulated Data](https://www.tandfonline.com/doi/full/10.1080/10691898.2020.1752859)
    > Example 3
  - Synthetic data; see the notebook [`causal_inference_gen.ipynb`](https://github.com/minireference/noBSstats/blob/main/data_generation/causal_inference_gen.ipynb).



### Example 2: learning time and test scores

- Dataset: [`learning2.csv`](./learning2.csv)
- Description: Data from a scenario in which intelligence reduces learning time,
  while both intelligence and learning time increase test scores.
- Format: CSV file that contain 1000 observations and 3 variables:
  - `iq`
  - `ltime`
  - `tscore`
- Source:
  - [Why We Should Teach Causal Inference: Examples in Linear Regression With Simulated Data](https://www.tandfonline.com/doi/full/10.1080/10691898.2020.1752859)
    > Example 3
  - Synthetic data; see the notebook [`causal_inference_gen.ipynb`](https://github.com/minireference/noBSstats/blob/main/data_generation/causal_inference_gen.ipynb).



### Example 3: collider bias

- Dataset: [`promotions.csv`](./promotions.csv)
- Description: Data from a scenario in which networking ability and competence
  are not causally related, but both lead to promotions.
- Format: CSV file that contain 1000 observations and 3 variables:
  - `ntwrk`
  - `comp`
  - `prom`
- Source:
  - [Why We Should Teach Causal Inference: Examples in Linear Regression With Simulated Data](https://www.tandfonline.com/doi/full/10.1080/10691898.2020.1752859)
    > Example 3
  - Synthetic data; see the notebook [`causal_inference_gen.ipynb`](https://github.com/minireference/noBSstats/blob/main/data_generation/causal_inference_gen.ipynb).



### Example 4: random assignment to avoid confounding

- Dataset: [`learning4.csv`](./learning4.csv)
- Description: Experiment in which students are randomly assigned 80 or 120 units of learning time,
  and both learning time and intelligence affect test scores.
- Format: CSV file that contain 1000 observations and 4 variables:
  - `iq`:
  - `group`:  
  - `ltime`: 
  - `tscore`
- Source:
  - [Why We Should Teach Causal Inference: Examples in Linear Regression With Simulated Data](https://www.tandfonline.com/doi/full/10.1080/10691898.2020.1752859)
    > Example 4
  - Synthetic data; see the notebook [`causal_inference_gen.ipynb`](https://github.com/minireference/noBSstats/blob/main/data_generation/causal_inference_gen.ipynb).




## Other datasets (TO DOCUMENT)



### Hard disks

- Dataset: [`hdisks.csv`](./hdisks.csv)
- Description:
- Format:
- Source:


### Interns

- Dataset: [`interns.csv`](./interns.csv)
- Description:
- Format:
- Source:


### Weight loss

- Dataset: [`wloss.csv`](./wloss.csv)
- Description:
- Format:
- Source:


### Movies

- Dataset: [`movies.csv`](./movies.csv)
- Description:
- Format:
- Source:


### Outliers

- Dataset: [`outliers2.csv`](./outliers2.csv)
- Description:
- Format:
- Source:


### OECD Better Life Index

- Dataset: [`oecd_bli.csv`](./oecd_bli.csv)
- Description:
- Format:
- Source:


### Four groups

- Dataset: [`fourgroups.csv`](./fourgroups.csv)
- Description: Synthetic dataset to use in ANOVA and LMs with a categorical predictor.
- Format: CSV file that contain 80 observations and 2 variables:
  - `group`: categorical with values `A`, `B`, `C`, and `D`
  - `value`: numerical
- Source: synthetic data; see the notebook [`fourgroup_gen.ipynb`](https://github.com/minireference/noBSstats/blob/main/data_generation/fourgroup_gen.ipynb).


### Alcohol
- Dataset: `alcohol.csv`
- Description: Synthetic mortality outcomes at 11 blood alcohol concentration (BAC) levels.
- Format: A CSV file with ?? observations and 3 variables:
  - `case_id`: unique identifier for each hypothetical case.
  - `bac`: BAC in percentage units (`0.08` means 0.08% BAC).
  - `died`: simulated outcome (`1` = death, `0` = survival).
- Source: Synthetic data generated by `alcohol_gen.ipynb`.



### NAME

- Dataset: [``](./)
- Description: 
- Format: CSV file that contain n observations and k variables:
  - `id`
- Source:


