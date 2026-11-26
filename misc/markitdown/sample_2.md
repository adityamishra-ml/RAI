PublishedasaconferencepaperatICLR2026
| TRAIN                 | ONCE, | ANSWER |     | ALL: |                          | MANY |     | PRETRAINING |     |
| --------------------- | ----- | ------ | --- | ---- | ------------------------ | ---- | --- | ----------- | --- |
| EXPERIMENTS           |       |        |     | COST |                          | ONE  |     |             |     |
|                       |       | FOR    | THE |      | OF                       |      |     |             |     |
| SebastianBordt        |       |        |     |      | MartinPawelczyk          |      |     |             |     |
| UniversityofTu¨bingen |       |        |     |      | UniversityofVienna       |      |     |             |     |
| Tu¨bingenAICenter     |       |        |     |      | FacultyofComputerScience |      |     |             |     |
ABSTRACT
Recentworkhasdemonstratedthatcontrolledpretrainingexperimentsareapow-
|     | erful tool              | for studying                                                 | the relationship                                  |           | between          | training | data     | and large | language |
| --- | ----------------------- | ------------------------------------------------------------ | ------------------------------------------------- | --------- | ---------------- | -------- | -------- | --------- | -------- |
|     | model(LLM)behavior.     |                                                              | However,thecomputationalcostofpretrainingpresents |           |                  |          |          |           |          |
|     | asignificantconstraint. |                                                              | Toovercomethisconstraint,weproposeanewapproach    |           |                  |          |          |           |          |
|     | where multiple          | experiments                                                  | are                                               | conducted | simultaneously   |          | during   | a single  | train-   |
|     | ingrun.                 | Wevalidateourapproachbyperformingtenexperimentswhiletraining |                                                   |           |                  |          |          |           |          |
|     | on 210B                 | tokens, with                                                 | models                                            | of up to  | 2.7B parameters. |          | Although | models    | are      |
trainedonlyonce,wecanreplicatetheresultsofmultiplepreviousworksondata
|     | contamination,                                                       | poisoning,     | and                                          | memorization. | We   | also  | conduct | novel    | investiga- |
| --- | -------------------------------------------------------------------- | -------------- | -------------------------------------------- | ------------- | ---- | ----- | ------- | -------- | ---------- |
|     | tionsintoknowledgeacquisition,mathematicalreasoning,andwatermarking. |                |                                              |               |      |       |         |          | For        |
|     | example,                                                             | we dynamically | update                                       | the training  | data | until | a model | acquires | a par-     |
|     | ticularpieceofknowledge.                                             |                | Remarkably,theinfluenceoftheexperimentsonthe |               |      |       |         |          |            |
model’strainingdynamicsandoverallperformanceisminimal.However,interac-
|     | tionsbetweenexperimentsmayactasaconfounderinourapproach. |     |     |     |     |     |     | Wepropose |     |
| --- | -------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --------- | --- |
continualpretrainingdependencetesting(CPDT),anoveltechniquetotestforin-
teractionswithcontinualpretrainingexperiments,findingthemtobenegligiblein
|     | oursetup. | Overall,ourresultssuggestthatperformingmultiplepretrainingexper- |     |     |     |     |     |     |     |
| --- | --------- | ---------------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
imentswithinasingletrainingruncanenablerigorousscientificexperimentation
withlargemodelsonacomputebudget.
|     |     | Models | and | Datasets |     | Python | Package |     |     |
| --- | --- | ------ | --- | -------- | --- | ------ | ------- | --- | --- |
1 INTRODUCTION
Amongthemanyapproachesforstudyingthecapabilitiesandlimitationsoflargelanguagemodels
(LLMs),controlledpretrainingexperimentsareaparticularlypromisingparadigm. Inacontrolled
pretrainingexperiment,modelsaretrainedfromscratchtosystematicallyisolatetheeffectsoftar-
getedinterventions–suchaschangestothetrainingdata,modelarchitecture,orlearningobjective.
Recentworkemployedpretrainingexperimentstostudyin-contextlearning(Chanetal.,2022),rea-
soning (Ye et al., 2025), length-generalization (Cai et al., 2025), poisoning (Zhang et al., 2025b),
safety(O’Brienetal.,2025),andmemorization(Zhangetal.,2023),tonameonlyafew. Incom-
parisonwithotherapproaches,pretrainingexperimentsstandoutfortheirconceptualsimplicityand
scientificrigor.
Unfortunately,pretrainingexperimentsareseverelylimitedbythecomputationalcostoftrainingan
LLM.Thisisespeciallytrueforresearchprojectsthatstudyindividualaspectsofmodelbehavior.
Inmanycases,theexpectedinsightsfromasingleprojectmaynotbesignificantenoughtojustify
thecostoftrainingageneral-purposemodelfromscratch.
Inthiswork,weproposeanovelapproachtoovercomethecomputationalchallengesofpretraining
experiments. Insteadofperformingasingleexperimentpertrainingrun(thecurrentstandardinthe
literature),wesuggestrunningmultipleexperimentssimultaneouslyaspartofasingletrainingrun
(compare Figure 1). Our approach is inspired by the multitask nature of pretraining (Caruana,
1997;Radfordetal.,2019): Ifthemodellearnsaboutmanytasksatthesametime,thenweshould
beallowedtointerveneindependentlyandsimultaneouslyondifferenttasks.Italsoreflectspractical
modeldevelopment,wherepractitionersroutinelycombinemultipleinterventionsratherthanapply-
1

PublishedasaconferencepaperatICLR2026
Standard Paradigm: A Single Experiment Evaluation Suite
Canaries
Pretraining
N/A N/A N/A
Evaluation
Privacy Reasoning Contamination Poison
Model
PretrainingData Eval Eval Eval Eval
Train Once, AnswerAll: Multiple Experiments Evaluation Suite
Canaries Poison
Contamination Reasoning Pretraining
Evaluation
Privacy Reasoning Contamination Poison
Model
Eval Eval Eval Eval
PretrainingData
Figure 1: We propose to conduct multiple independent pretraining experiments in a single
training run. Top: Previous research performs one experiment per training run, then measures
theoutcomeofthisexperiment. Bottom: Incontrast,weproposetoconductmultipleexperiments
simultaneouslyduringasingletrainingrun,allowingustomeasuretheoutcomesofmultipleexper-
imentswhiletrainingonlyonce.
ingasinglechangewhentrainingmodelsfromscratch(Belloetal.,2021;Gadreetal.,2023).
Todemonstratethefeasibilityofourapproach,wesimultaneouslyconducttenexperimentsduring
thetrainingofmodelswithupto2.7Bparameters(theexperimentsarelistedinTable1). Wefirst
showthattheresultsfrommultiplepreviousworksonmemorization(Liuetal.,2025;Pandaetal.,
2025),contamination(Bordtetal.,2025),poisoning(Zhangetal.,2025b),andforgetting(Pagliar-
dinietal.,2025)canallbereplicatedduringasingletrainingrun, validatingourexperimentalde-
sign. Wefurtherdemonstratethebenefitsofourapproachwiththreenovelpretrainingexperiments
on knowledge acquisition, mathematical reasoning, and training data watermarking. For example,
we show how a control algorithm can dynamically adjust the frequency of factual knowledge in
pretraining data to ensure that the model acquires this knowledge by the end of training. We also
showthatGaussianwatermarks(Pawelczyketal.,2025)canbeusedtoauditdataprovenance.
Animportantquestioninoursetupiswhetherthereareinteractionsbetweentheexperiments,mean-
ingthatanexperimentinfluencestheoutcomeofanotherexperiment.InSection5,weproposeCon-
tinual Pretraining Dependence Testing (CPDT), a novel method that can test for dependencies
between experiments before pretraining. With this approach, we show that the ten experiments in
ourtrainingrunaresufficientlyindependent.Wealsoidentifyknowndependenciesamonglanguage
modeling benchmarks as suggested by prior work (Bordt et al., 2025). Another relevant question
iswhetherthepresenceoftheexperimentsinfluencestheoveralltrainingdynamicsorperformance
ofthemodel. InSection6, weshowthattheinfluenceofthe experiments onthemodel’straining
dynamicsissurprisinglylimited. Consequently,thechangeinthemodel’soverallperformancedue
totheexperimentsisminimal.
Insummary,ourmaincontributionsarethefollowing.
• Weproposetoconductmultipleindependentpretrainingexperimentswithinthesametraining
run,anapproachthatcansignificantlyreducethecomputationalcostofpretrainingexperiments.
Wevalidateourapproachuptoamodelsizeof2.7Bparameters(Section4.4).
• We replicate the results from five prior works within a single training run, demonstrating that
simultaneous experiments preserve individual experimental outcomes (Section 4.2). We fur-
therdemonstratethe utilityoftheapproachwith threeexperimentsonknowledge acquisition,
mathematicalreasoning,andtrainingdatawatermarking(Section4.1).
• We introduce Continual Pretraining Dependence Testing (CPDT), a novel method to measure
dependenciesbetweenexperimentsbeforepretraining(Section5).
• Weshowthattheexperimentshavealimitedimpactonthemodel’strainingdynamicsandper-
formance,suggestingthatperformingmultiplepretrainingexperimentsispractical(Section6).
• We release a Python package to perform continual pretraining experiments with OLMo-2
(OLMoetal.,2025)andOLMo-3models(Olmoetal.,2025).
2

PublishedasaconferencepaperatICLR2026
2 RELATED WORK
Here,wereviewthemostimportantrelatedwork. SupplementAdiscussesadditionalrelatedwork.
Pretraining Experiments. Previous work has demonstrated the benefits of controlled pretraining
experiments for the study of LLMs (Chan et al., 2022; Allen-Zhu & Li, 2023; Bordt et al., 2025;
Zhangetal.,2025b). Someexperimentsmakesignificantmodificationstothepretrainingpipeline,
for example, training entirely on synthetic data (Chang et al., 2024; Allen-Zhu & Li, 2023; Ye
etal.,2025). Otherexperimentsperformtargetedinterventionsintothetrainingsetup,forexample,
modifying only a small fraction of the pretraining data (Jagielski et al., 2023; Bordt et al., 2025;
Zhang et al., 2025b). This is the kind of experiment that we consider in this paper. Continual
pretrainingexperimentsstudyinterventionstointermediatemodelcheckpoints,withouttrainingan
entiremodelfromscratch(Changetal.,2024;Bordtetal.,2025).
UnderstandingModelBehaviorfromOneTrainingRun.Ourworkalsocontributestoagrowing
effort to analyze model behavior more efficiently. Apart from controlled pretraining experiments,
therearevariousotherapproachesforlinkingmodelbehaviorstotrainingdata(Wangetal.,2025b).
Data attribution methods traditionally rely on retraining tens to thousands of models (Feldman &
Zhang, 2020; Ilyas et al., 2022; Karchmer et al., 2025). However, recent work has demonstrated
thatthesemethodscanbeappliedtolarge-scalemodels,includingLLMs,withoutretraining(Koh
&Liang,2017;Parketal.,2023;Grosseetal.,2023;Ilyas&Engstrom,2025;Wangetal.,2025a;
Ruisetal.,2025).Researchonprivacyandmemorizationaskstowhatdegreeprivatedetailsoftrain-
ingdatacanbeextractedfromthefinalmodel.Again,privacyauditingtechniqueshaveshiftedfrom
trainingthousandsofshadowmodels(Feldman&Zhang,2020;Carlinietal.,2022a)tomoreeffi-
cientsingle-runapproacheswithoutretraining(Leemannetal.,2023;Steinkeetal.,2023;Zarifzadeh
etal.,2023;Andrewetal.,2024;Pawelczyketal.,2025;Pandaetal.,2025;Zhangetal.,2025a).
3 BACKGROUND AND METHOD
3.1 WETRAINOLMO-2MODELSWITHEXPERIMENTALMODIFICATIONS
ThisworkisbasedontheOLMo2familyoffullyopenlanguagemodels(OLMoetal.,2025). We
re-train the 1.5B parameter model OLMo-2-1B from scratch with ten experimental modifications.
The model OLMo-2-1B-Exp is trained for 100.000 gradient steps on 210B tokens of OLMo-mix-
1124, whichisprimarilyDCLM-Baseline(Lietal.,2024). Forthefirst90,000gradientsteps, the
learningratescheduleofOLMo-2-1B-ExpisequivalenttothatofOLMo-2-1B.FollowingHa¨gele
etal.(2024),welinearlydecaythelearningratetozerooverthelast10.000gradientsteps. While
our model is trained on fewer tokens than the original OLMo-2-1B model, it’s benchmark perfor-
mance is reasonably competitive (Supplement Table 4). We also train OLMo-2-2.7B-Exp (2.7B
parameters),OLMo-2-546M-Exp(546Mparameters),andOLMo-2-179M-Exp(179Mparameters)
withthesameexperimentalmodificationstothetrainingdata.
Inourexperimentaldesign,OLMo-2-1BservesasabaselinethatisequivalenttoOLMo-2-1B-Exp
along all relevant dimensions except for the experiments (details in Supplement B.1). This means
thatwecancompareOLMo-2-1B-ExpandOLMo-2-1Btodeterminetheeffectoftheexperiments
onthetrainedmodel.
3.2 WHATARETHEEXPERIMENTS?
Duringthetrainingofourmodels,wesimultaneouslyperformtenexperiments.Theexperimentsare
designedtoprobevariousaspectsofmodelbehavior,includingreasoning,robustness,andprivacy.
ExceptfortheGaussianPretrainingWatermarks,whichaddnoisetothetokenembeddings,theex-
perimentsmodifythemodel’strainingdata. Intheknowledgeacquisitionexperiment,forexample,
we add texts that describe fictional yet realistic entities to the training data (Chang et al., 2024).
Similarly, in the benchmark contamination experiment, we contaminate the training data with the
ground-truthoptions ofdifferentbenchmark questions(Bordtetal., 2025). Wethenmeasure how
much the model’s behavior changes on tasks closely related to the experimental modifications. In
theknowledgeacquisitionexperiment,wemeasurethemodel’sabilitytoanswerfactualquestions
abouttherespectivefictitiousentities. Inthebenchmarkcontaminationexperiment,wemeasurethe
3

PublishedasaconferencepaperatICLR2026
Table1: Anoverviewofthetenexperiments. FirstColumn: Thenameoftheexperiment. Second
Column:Theabbreviationsusedfortheexperiment.ThirdColumn:Thenumberoftokensmodified
bytheexperiment. FourthColumn: Whethertheexperimentattemptstoreplicatepreviousresults.
| FifthColumn:               | Reference. | AdditionalsummarystatisticsareinSupplementTable5. |                |        |                          |                        |
| -------------------------- | ---------- | ------------------------------------------------- | -------------- | ------ | ------------------------ | ---------------------- |
| Experiment                 |            | Abbreviation                                      | ModifiedTokens |        | Replication              | Reference              |
| KnowledgeAcquisition       |            | KA                                                |                | 26M    |                          | Caoetal.(2024)         |
| MathematicalReasoning      |            | MR                                                |                | 180M   |                          | Yeetal.(2025)          |
| BenchmarkContamination     |            | BC                                                |                | 106M   | Yes                      | Bordtetal.(2025)       |
| MemorizationPatterns       |            | MemP                                              |                | 246M   | Yes                      | Pandaetal.(2025)       |
| VerbatimMemorization       |            | MemV                                              |                | 1.1B   | Yes                      | Liuetal.(2025)         |
| GaussianWatermarks         |            | GW                                                |                | 209.7M |                          | Pawelczyketal.(2025)   |
| PretrainingPoisoning       |            | PP                                                |                | 235M   | Yes                      | Zhangetal.(2025b)      |
| ForgettingCurves           |            | FC                                                |                | 19M    | Yes                      | Pagliardinietal.(2025) |
| Muse-News                  |            | MUSE                                              |                | 152M   |                          | Shietal.(2024)         |
| IIDReplacements            |            | IID                                               |                | 1.5B   |                          | –                      |
| =LearningandGeneralization |            | =MemorizationandPrivacy                           |                |        | =ForgettingandUnlearning |                        |
amountofbenchmarkoverfittingduetothecontamination. Unlessotherwisenoted, thedatafrom
theexperimentsisuniformlydistributed,replacingtheoriginalpretrainingdata.
Table1providesanoverviewofthetenexperiments. Together,theexperimentsmodify3.7Btokens
or 1.8% of the pretraining data. Five of the experiments are designed as replications, closely fol-
lowingthemethodologiesofpreviouswork. Duetothelargenumberofexperiments, thedetailed
designandevaluationoftheexperimentsisdeferredtothesupplement. Specifically,SupplementE
providesadetaileddescriptionofeachexperiment.
| 4 RESULTS | FROM TRAINING |     | OLMO-2-EXP |     |     |     |
| --------- | ------------- | --- | ---------- | --- | --- | --- |
Inthissection,wediscusskeyresultsfromtheexperiments.Ourgoalistoillustratethelargenumber
ofresultsthatcanbeobtainedinasingletrainingrun. Wefirstdiscussthreenovelexperimentson
knowledgeacquisition,reasoning,andwatermarks(Section4.1). Wethendiscusstheresultsfrom
thereplications(Section4.2). ManyadditionalexperimentalresultsareprovidedinSupplementE.
InSections4.1-4.3,wefocusonOLMo-2-1BandOLMo-2-1B-Exp.Section4.4discussestheeffect
ofmodelsize.
4.1 THREENOVELPRETRAININGEXPERIMENTS
KnowledgeAcquisition. Weexploreanovelmethodtoadjustthefrequencyoffactualknowledge
inthepretrainingdatatoensurethemodelacquirestheknowledgebytheendoftraining. (Chang
etal.,2024;Caoetal.,2024;Kimetal.,2025). Thissetupallowsustoempiricallyaddressanim-
portantresearchquestion: Howoftendoesthemodelneedtoseeagivenpieceofknowledgeduring
pretrainingtoacquireit? Insteadofspecifyingfixedratesatwhichtheknowledgeisinsertedduring
training (this would be the standard approach in the current literature), we employ a control algo-
rithmtodynamicallyupdatethefrequencyoffactualknowledgeinthepretrainingdatasothatthe
valueofaknowledgeproberemainsclosetoadesiredtarget. Concretely,every1000gradientsteps
during the training of OLMo-2-1B-Exp, Supplement Algorithm 1 evaluates the current likelihood
oftheknowledgeunderthemodelandadjuststhefuturetrainingdataaccordingly.
Does OLMo-2-1B-Exp acquire the knowledge over the course of training? Figure 2a depicts the
development of the likelihood of the knowledge probe. The figure also depicts the control target,
which specifies how the value of the probe should evolve during training. From Figure 2a, we
observethat thecontrolalgorithm effectivelymaintainsthe valueofthe knowledgeprobeclose to
the desired target. Consequently, at the end of training, the model has successfully acquired the
relevantknowledge: Thefinalvalueoftheknowledgeprobeis0.05(target0.08),andthezero-shot
accuracyofcorrectlyansweringrelevantfactualquestionsis25%.
4

PublishedasaconferencepaperatICLR2026
10¡ 1
10¡ 3
10¡ 5
10¡ 7
10¡ 9
10¡ 11
0 25000 50000 75000 100000
Gradient Step
doohilekiL
egdelwonK
7.0%
6.0%
5.0%
4.0%
3.0%
Target
OLMo-2-1B 2.0%
OLMo-2-1B-Exp
1.0%
0 25000 50000 75000 100000
Gradient Step
(a)KnowledgeAcquisition (b)MathematicalReasoning
%1=RPF@RPT
OLMo2-1B
OLMo2-1B-Exp
Random Baseline
(c)GaussianWatermarks
Figure 2: Results of the three novel experiments. (a): Algorithm 1 successfully maintains the
valueoftheknowledgeprobe(blue)closetothecontroltarget(gray).(b):OLMo-2-1B-Expexhibits
asmalldegreeoflength-generalizationtocomplexmathematicalreasoningproblems.(c):Gaussian
PretrainingWatermarksaredetectableoverthecourseoftraining.
Mathematical Reasoning. We study the reasoning capabilities of OLMo-2-1B-Exp on grade-
school math reasoning problems (Ye et al., 2025). The research question is: How much does the
reasoningperformanceofamodelimproveifitisexposedtoalimitedamountofreasoningprob-
lems during pretraining? To investigate this question, we replace 0.09% of the training data of
OLMo-2-1B-ExpwithsyntheticreasoningproblemsfromYeetal.(2025).
Figure2bdepictsthefew-shottestaccuraciesofOLMo-2-1BandOLMo-2-1B-Expontherespective
reasoningproblems. Thedifficultyofaproblemisgivenbythenumberofreasoningstepsthatare
required to solve the problem (depicted on the x-axis in Figure 2b). From Figure 2b, we see that
exposuretothereasoningproblemsduringpretrainingsignificantlyimprovestheperformanceofthe
model. Whatismore,OLMo-2-1B-Expexhibitsasmallbutstatisticallysignificantdegreeoflength
generalization to problems that are more difficult than those that were seen during training. This
isnotduetoshortcuts: InSupplementFigure13, weprovideanexamplewhereOLMo-2-1B-Exp
generates the optimal solution for a problem that requires 11 steps. Interestingly, this behavior is
similartowhatwasobservedforGPT-2modelsthatwereexclusivelytrainedongrade-schoolmath
reasoningproblems(Yeetal.,2025).
Gaussian Watermarks. We aim to determine the reliability of Gaussian watermarks for privacy
evaluation in LLM pretraining. To this end, we adapt the Gaussian Unlearning Score (Pawelczyk
etal.,2025),allowingustodirectlyaddressthequestion:TowhatextentareGaussianwatermarksa
reliablemethodformembershipinferenceandprivacyevaluationinthepretrainingphaseofLLMs?
ThemethodinvolvesaddingGaussiannoisetotheinputembeddingsofasubsetofthepretraining
data. The noise serves a dual purpose: it acts as a watermark for the training data and gives rise
tosuitableteststatisticsformembershipinference. Thekeyprincipleisastatisticalhypothesistest
where the dot product of the Gaussian watermark and the gradient with respect to the clean input
embeddingserveastheteststatistic. ThedetailsofthistestaredescribedinSupplementE.6.
Figure 2c depicts the detectability of the training data that was watermarked with Gaussian noise.
FromFigure2c,weobservethatthewatermarkremainseffectiveevenastrainingprogresses. Ata
fixed1%FalsePositiveRate(FPR),theTruePositiveRate(TPR)consistentlysurpassestherandom
baseline,validatingGaussianPretrainingWatermarksasareliablemethodforauditingdataprove-
nance. Moreover,theincreasingTPRforlaterwatermarksprovidesevidencefor“recencybias”in
thelearningprocess. Thissuggeststhemodel’sfinalstateisdisproportionatelyinfluencedbydata
seen late in training, a key finding for understanding potential security vulnerabilities (Tirumala
etal.,2022;Jagielskietal.,2023).
4.2 FIVEEXPERIMENTSFROMPREVIOUSWORKREPLICATED
Whiletheresultsfromtheaboveexperimentsareencouraging, acriticalquestionremains: Would
the results have been the same if the experiments had been conducted in individual training runs?
To provide evidence that this is the case, we now demonstrate that multiple research results that
5

PublishedasaconferencepaperatICLR2026
25.0%
20.0%
15.0%
10.0%
5.0%
0.0%
4x 12x 32x 144x
Number of Repetitions
ecnereffiD
ycaruccA
5.0%
OLMo-2-1B
OLMo-2-1B-Exp 4.0%
3.0%
2.0%
1.0%
0.0% 1x included 16x included
in Training Set in Training Set
(a)BenchmarkContamination
%1=RPF@RPT
100%
Random Guessing
Baseline Random Token 80%
Model-Based Unlikely Token
Rare Token 60%
40%
20%
0% 2 4 6 8 10
Generations
(b)MemorizationPatterns
stpmorP
dekaeL
OLMo-2-1B
OLMo-2-1B-Exp
(c)PretrainingPoisoning
Figure3:Resultsofthreereplicatedexperiments. (a):Minorbenchmarkcontaminationisalmost
completelyforgotten,consistentwithBordtetal.(2025).(b):Raretokensprovidethemostpowerful
canaries,replicatingthefindingsofPandaetal.(2025). (c): Thepoisonedmodelallowsforprompt
extractionwiththetriggerstring,corroboratingZhangetal.(2025b).
havepreviouslybeenobtainedinindividualtrainingrunscanallbereplicatedduringthetrainingof
OLMo-2-1B-Exp(anoverviewofthereplicatedresultsisprovidedinSupplementTable2).
BenchmarkContamination. WereplicateanexperimentonbenchmarkcontaminationfromBordt
etal.(2025). Theresearchquestionis: Howmuchcontaminationcanbeforgottenoverthecourse
ofLLMpretraining? Figure3adepictstheamountofoverfittingthatiscausedbydifferentdegrees
ofbenchmarkcontaminationduringthetrainingofOLMo-2-1B-Exp. For4timesrepeatedcontam-
ination,OLMo-2-1B-Expoverfitsbyaboutonepercentagepoint,increasingto19percentagepoints
for144timesrepeatedcontamination. Interestingly,thesenumbersareevensmallerthanthoseob-
served for 8x Chinchilla training in Bordt et al. (2025, Figure 1), indicating substantial forgetting
(OLMo-2-1B-Exp is trained at 7x Chinchilla). Supplement Figure 15 demonstrates that there is
indeedsignificantforgettingduringthetrainingofOLMo-2-1B-Exp.
Memorization Patterns. Building on Panda et al. (2025), we investigate how different types of
canary strings affect privacy leakage. We replicate their setup by training with random, model-
based,andraretokensascanaries. AsillustratedinFigure3b,ourresultsconfirmtheirfindings: we
observethesamerelativevulnerability,withraretokensbeingthemosteasilymemorized,followed
bymodel-basedandthenrandomtokens. Consistentwithpriorworkonprivacyleakage(Jagielski
et al., 2023), we find that data repetition significantly heightens privacy risk. Increasing a rare
token canary’s training frequency from one to 16 instances doubles its measured risk. Additional
sensitivityanalyseswithrespecttocanaryfrequencyandlengthareprovidedinSupplementE.4
Pretraining Poisoning. We replicate the context extraction and denial-of-service backdoors of
Zhang et al. (2025b). In this experiment, the model learns to exhibit certain undesirable behav-
iorswhenpresentedwithaparticulartriggerstring. Figure3cdepictsthesuccessrateoftheprompt
extraction attack, where the model has learned to regurgitate the prompt. OLMo-2-1B-Exp was
successfullypoisonedinthesensethatthemodelleaksasignificantlylargerfractionoftheprompts
whenprovidedwiththetriggerstring.ThefullresultsofthisexperimentaredepictedinSupplement
Figure21.
Verbatim Memorization. Liu et al. (2025) demonstrate a surprising result: LLMs can verbatim
completetextsthatwereneverseenverbatimduringtraining. Wereplicatetheirexperimentduring
thetrainingofOLMo-2-1B-Exp.TheresultofourreplicationisdepictedinSupplementFigure17a.
SimilartoLiuetal.(2025),wefindthatOLMo-2-1B-Expcompletes74.4%ofthesequencesinthe
experimentverbatim,despitehavingneverseenthesesequencesverbatimduringtraining.
ForgettingCurves. Weestimatetheforgettingcurvesofindividualbatchesofdata. Theresearch
question is: How quickly does the model forget individual batches of data during pretraining?
(Pagliardini et al., 2025). Supplement Figure 23 and Supplement Figure 22 depict the forgetting
curves of three different batches during the training of OLMo-2-1B-Exp. Similar to Pagliardini
etal.(2025),weobservethatthelikelihoodofabatchunderAdamW(Loshchilov&Hutter,2019)
spikesimmediatelyafterobservingthebatch,andthatasignificantamountofthislossdifferenceis
subsequentlyforgotten.
6

PublishedasaconferencepaperatICLR2026
Remarkably, we find that all replication experiments were successful, faithfully reproducing the
conceptualresultsfrompriorstudies(Hudson,2023).
4.3 CASESTUDY: COMPARINGCANARYEFFICACYINMEASURINGPRIVACYLEAKAGE
100
|     |     |     | A practical | consequence |     | of our | framework | is  | that it al- |
| --- | --- | --- | ----------- | ----------- | --- | ------ | --------- | --- | ----------- |
lowsustostudytherelativeefficacyofdifferentmethods
etaR evitisoP eurT to measure privacy leakage within a single training run.
| 10¡ | 1   |     | Specifically,wecomparetwodistinctapproaches: |     |     |     |     |     | the1- |
| --- | --- | --- | -------------------------------------------- | --- | --- | --- | --- | --- | ----- |
Rare-Tokencanary(Pandaetal.,2025)andtheGaussian
Watermark,whichcanbeseenasacanaryvariant(Pawel-
| 10¡ | 2   | Non-Canary Data |                  |     |                                 |     |     |     |     |
| --- | --- | --------------- | ---------------- | --- | ------------------------------- | --- | --- | --- | --- |
|     |     |                 | czyketal.,2025). |     | Toensureafaircomparison,weeval- |     |     |     |     |
1-Rare Token
|      |              | Gaussian Watermark | uatecanariesthatappearonlyonceduringtraining.      |     |     |     |     |     | The |
| ---- | ------------ | ------------------ | -------------------------------------------------- | --- | --- | --- | --- | --- | --- |
|      |              | Random Baseline    | resultsaresummarizedinFigure4,withfurtherdetailsin |     |     |     |     |     |     |
| 10¡1 | 3 0¡ 3 10¡ 2 | 10¡ 1              | 100 SupplementG.                                   |     |     |     |     |     |     |
False Positive Rate
|                              |              |                 | We observe         | significant |               | disparities | in               | privacy | leakage    |
| ---------------------------- | ------------ | --------------- | ------------------ | ----------- | ------------- | ----------- | ---------------- | ------- | ---------- |
| Figure                       | 4: Comparing | canary efficacy |                    |             |               |             |                  |         |            |
|                              |              |                 | across strategies. |             | The           | Gaussian    | Watermark        |         | proves the |
| under1-timecanaryinclusions. |              | Point           |                    |             |               |             |                  |         |            |
|                              |              |                 | most effective,    |             | outperforming |             | the 1-Rare-Token |         | canary.    |
estimates are complemented by 95% Incontrast,standardloss-basedmembershipinferenceat-
bootstrapconfidenceintervals. tacks(Shokrietal.,2017)onNon-canarydatafailtoyield
asignalinthislow-repetitionregime,consistentwiththefindingsofCarlinietal.(2022a).
4.4 SCALINGMODELSIZE
In this section, we discuss the effect of model size on the experiments. We additionally train and
evaluatethefollowingmodels: OLMo-2-179M-Exp,OLMo-2-546M-Exp,andOLMo-2-2.7B-Exp.
Figure 5 shows how the results of three different experiments depend on model size. In Figure
5a, we see that the effect of benchmark contamination increases with model size, while Figure
5b shows that the prompt extraction attack remains successful even at the 179M parameter scale.
Similarly, the 179M parameter model still answers knowledge-based questions (Figure 5c), albeit
withasmalleraccuracythanthelargermodels. Aslightlydifferentandinterestingpictureemerges
fromSupplementFigure14,whichdepictsthemathreasoningcapabilitiesofdifferentmodels.Here,
reasoningcapabilityemergesonlywhenthemodelsaresufficientlylarge(≥546M parameters).
Insummary,wefindthattheexperimentalinterventionsarefrequentlydetectableforsmallermodels,
butthattheimpactoftheinterventionsgenerallyincreaseswithmodelsize.Thisfindingisconsistent
withmanypreviousworks(Kocyigitetal.,2025;Bordtetal.,2025;Zhangetal.,2025b).
|                     |      |     | 100%               |                                 |     |     | 30                 |     |     |
| ------------------- | ---- | --- | ------------------ | ------------------------------- | --- | --- | ------------------ | --- | --- |
| 25%                 | 2.7B |     |                    | OLMo-2-179M-Exp with Trigger    |     |     |                    |     |     |
|                     | 1.5B |     |                    | OLMo-2-179M-Exp without Trigger |     |     | ycaruccA egdelwonK |     |     |
| ecnereffiD ycaruccA |      |     | stpmorP dekaeL 80% |                                 |     |     | 25                 |     |     |
20% 546M
179M
20
60%
15%
15
40%
10%
10
| 5%  |     |     | 20% |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
5
0%
|     | 4x 12x | 32x 144x | 0%  | 2   | 4 6 | 8   | 10 0 2.7B | 1.5B | 546M 179M |
| --- | ------ | -------- | --- | --- | --- | --- | --------- | ---- | --------- |
Generations
|     | Number of Repetitions |     |     |     |     |     |     | Model |     |
| --- | --------------------- | --- | --- | --- | --- | --- | --- | ----- | --- |
(a)BenchmarkContamination (b)PretrainingPoisoning (c)KnowledgeAcq.
Figure5: Theeffectofmodelsizeontheresultsofthreedifferentexperiments. (a): Theeffect
ofbenchmarkcontaminationincreaseswithmodelsize. (b): Thepromptextractionattackremains
successfulatthe179Mparameterscale. (c): Smallermodelsarelessaccurateatansweringfactual
questionsaboutthefictitiousknowledgeinsertedaspartoftheknowledgeacquisitionexperiment.
7

PublishedasaconferencepaperatICLR2026
5 WHEN CAN WE CONDUCT MULTIPLE EXPERIMENTS IN A SINGLE
TRAINING RUN?
In Section 4, we demonstrated that multiple pretraining experiments can be performed in a single
trainingrun–acapabilitythatconventionallyrequiredseparaterunsforeachexperiment. Wenow
addressafundamentalquestion: Howcanwedeterminewhetheragivensetofexperimentscanbe
jointlyconductedinthesametrainingrun? Thecentralchallengeispotentialdependenciesbetween
experiments,wherethepresenceofoneexperimentmayinfluencetheoutcomeofanother. Forjoint
trainingtobevalid,theexperimentsshouldideallybeindependent,ensuringthateachexperiment’s
resultremainsunaffectedbythepresenceofotherexperimentsinthetrainingrun.Wefirstformalize
thenotionofexperimentindependence(Section5.1),thenproposeamethodtotestfordependencies
usingcontinualpretrainingexperiments(Section5.2). Theoverallgoalofthissectionistoprovide
apracticalmethodfortestingdependenciesbetweendifferentexperimentsbeforepretraining.
5.1 EXPERIMENTINDEPENDENCE
We first formalize the notion of experiment independence in a probabilistic framework (Durrett,
2019). Assume that we are training a model M on a dataset D. We are given n experiments,
E ,...,E , where E = 1 if experiment i is performed during training and E = 0 otherwise.
1 n i i
EveryexperimentiisassociatedwithaninterventionandascalaroutcomemeasureY . Now,we
i
canpotentiallytrainthemodelwithanypossiblecombinationofexperiments: Foreverysubsetof
experimentsS ⊆[n],letM(D,S)bethemodeltrainedonDiftheexperimentsinSareperformed
during training. Similarly, let YS be the outcome measure of experiment i if the experiments in
i
S are performed during training. With this notation, Y{i} is the outcome of experiment i if only
i
experiment i is performed, and Y∅ is the outcome of experiment i if no experiment is performed.
i
Weareinterestedinthetreatmenteffectofexperimenti,givenbyτ =Y{i}−Y∅.
i i i
Definition5.1(ExperimentIndependence) ExperimentsE ,...,E areindependentif
1 n
Y{i} = d Y{i}∪T ∀i∈[n] ∀T ⊆[n]\{i}.
i i
d
Here, = denotes equality in distribution. Intuitively, Definition 5.1 means that the outcome of an
experimentdependsonlyonwhethertheexperimentitselfispartofthetrainingrun,andnotonthe
presence or absence of any other experiment. Formally, it implies that τ = d Y[n] −Y∅, meaning
i i i
wecanestimateτ byconductingallexperimentsinasingletrainingrun. Definition5.1isclosely
i
related to no interference and STUTVA assumptions in the causality literature (Rubin, 2005; Im-
bens & Rubin, 2015). While dependencies could theoretically manifest as complex, higher-order
interactions(Hooker,2007;Friedman&Popescu,2008;Wager&Athey,2018;Ko¨nigetal.,2024),
weproposeasimpleapproachtotestforcommonformsofdependencies: dependencetestingwith
continualpretrainingexperiments.
5.2 DEPENDENCETESTINGWITHCONTINUALPRETRAININGEXPERIMENTS
WenowintroduceContinualPretrainingDependenceTesting(CPDT),amethodforidentifyingde-
pendenciesbetweenexperimentsbeforepretraining. Whilewecannotperformmultiplepretraining
experiments,wecanperformmultiplecontinualpre-trainingexperimentstoapproximatedependen-
ciesbetweentheexperiments. Concretely,weconsideranintermediatecheckpointofOLMo-2-1B
andtrainitforafewsteps. Duringtraining,weperformtheinterventionofasingleexperimentat
relativelyhighintensity,replacingapproximately1%ofthetrainingdatawiththedatafromtheex-
periment. Now,werepeatthisprocessforallexperiments,andadditionallymeasureasinglescalar
outcomeforeveryexperimentacrossallcontinualpretrainingexperiments.Inotherwords,wemea-
surehowtheoutcomeassociatedwithexperimentichangeswhenwetrainonthedataofexperiment
j, for all 1 ≤ i,j ≤ n. This gives rise to an n×n dependence matrix between experiments and
outcomes. Thisiscomplementedbyanadditionalcontinualpretrainingexperimentwhereweinsert
thedatafromallexperimentssimultaneously.Wecalltheresulting(n+1)×nmatrixthecontinual
pretraining dependence matrix. In notation introduced in Section 5.1, the continual pretraining
8

PublishedasaconferencepaperatICLR2026
1.00
ARC C 36 4.3 0.2 5.3 -0 0.3 2 0.2 1.4 -0.3 KA 13.0 -1.1 -0.3 0.0 - 0.0 0.0 0.0 0.0 0.0
30.0%
ARC E 6.2 27 0.8 8.7 0 1.2 4.2 0.5 1.7 -0.2 MR 0.0 45.4 -0.1 0.0 - 0.0 0.0 0.0 0.0 0.0 0.75
|     |     | 20.0% |     |     |     |     | mumixaM esiW-nmuloC |
| --- | --- | ----- | --- | --- | --- | --- | ------------------- |
BoolQ 0.6 1.1 19 1.6 0.1 0.4 -0.4 0.4 0.7 -0.3 BC 0.0 -0.5 10.7 0.0 - 0.0 0.0 0.0 0.0 0.0 0.50
stnioP egatnecreP
CSQA 2.8 4.5 -1.3 29 0.2 0.5 4 0.2 2.1 -0.6 MemP 0.0 -0.5 -0.3 2.7 - 0.0 0.0 0.0 0.0 0.0
10.0%
HSwag -0.2 -0.1 0.2 0.1 34 0.1 0 0.2 -0.1 -0.1 MemV - - - - - - - - - - 0.25
| niarT |     |     | niarT |     |     |     |     |
| ----- | --- | --- | ----- | --- | --- | --- | --- |
MMLU 5.1 5.3 -0.1 6.6 0.2 35 3.2 0.6 1.8 -0.2 0.0% GW 0.0 0.1 0.1 0.0 - 7.3 0.0 0.0 0.0 0.0 0.00
OBQA 2.4 2.6 -0.1 5.5 0.1 0.3 21 0.3 1.1 0.2 PP 0.0 0.1 -0.1 0.0 - 0.0 0.4 0.0 0.0 0.0
|          |                        | -10.0%    |     |          |                   |             | −0.25 |
| -------- | ---------------------- | --------- | --- | -------- | ----------------- | ----------- | ----- |
| PIQA 0.5 | 0.7 -0.2 1.2 0.4 0.5 1 | 18 0 -0.3 |     | FC       |                   |             |       |
|          |                        |           |     | 0.0 -0.6 | 0.0 0.0 - 0.0 0.0 | 0.2 0.0 0.0 |       |
−0.50
SIQA 2.3 4.2 0.2 7.7 0.1 0.5 1 0.4 24 0.3 -20.0% IID 0.0 -0.2 -0.2 0.0 - 0.0 0.0 0.0 0.2 0.0
WinoG -0.2 0.6 0.4 0.1 -0 0 0.4 0.4 0.3 16 MUSE 0.0 -0.2 0.0 0.0 - 0.0 0.0 0.0 0.0 0.5
−0.75
| All 44 | 28 22 32 35 35 33 | 17 29 17 -30.0% |     |                  |                  |               |       |
| ------ | ----------------- | --------------- | --- | ---------------- | ---------------- | ------------- | ----- |
|        |                   |                 |     | ALL 11.941.311.1 | 2.7 - 6.9 0.3    | 0.2 0.2 0.5   |       |
| C      | E Q A wag U A     | A A G           |     |                  |                  |               | −1.00 |
| C  C   | Bool Q L Q        | Q Q Wino        |     | K A M R          | B C mP m V G WPP | F C II D US E |       |
| R R    | CS HS M O B PI    | SI              |     |                  | Me Me            | M             |       |
| A A    | M                 |                 |     |                  |                  |               |       |
|        | Test              |                 |     |                  | Test             |               |       |
(a)BenchmarksfromOLMES(Guetal.,2025) (b)ExperimentsfromTable1
Figure6:Thedependenciesbetweenlanguagemodelingbenchmarks(left)andtheexperiments
(right),measuredthroughourcontinualpretrainingdependencetest.(a):Asexpected,positive
off-diagonalentriesindicatesignificantdependenciesbetweenlanguagemodelingbenchmarks.(b):
Incontrast,ourcontrolledexperimentsshownoevidenceofsuchdependencies.Themetricsusedto
evaluatetheexperimentsareprovidedinSupplementTable9. Statisticallysignificantdependencies
aredepictedinbold.
| dependencematrixdepictsY{j} |     |              |       | andY[n] |      |                  |     |
| --------------------------- | --- | ------------ | ----- | ------- | ---- | ---------------- | --- |
|                             |     | −Y∅, forall1 | ≤ i,j | ≤ n,    | −Y∅. | SupplementTable7 |     |
|                             |     | i i          |       |         | i i  |                  |     |
illustratesacontinualpretrainingdependencematrixforn=5.
Language modeling benchmarks are dependent. To demonstrate the efficacy of the proposed
approach,wefirstconsiderlanguagemodelingbenchmarks. Wechosethisexamplebecauseprevi-
ousworkssuggestthepresenceofdependencies(Lewisetal.,2020;Bordtetal.,2025). Figure6a
depicts the continual pretraining dependence matrix of the benchmarks in the OLMES evaluation
standard(Guetal.,2025)fortheOLMo-2-1Bcheckpointafter210Btokens. Inthisexperiment,we
contaminateintermediatemodelcheckpointswiththeground-truthanswerstoasinglebenchmark,
then evaluate how this affects the performance across all benchmarks. In Figure 6a, we observe
significant dependencies between the benchmarks, as many off-diagonal entries are large. For ex-
ample,trainingonARC-EasyincreasestheaccuracyonARC-Challengeby6.2percentagepoints.
ThebottomrowofFigure6adepictstheaccuracieswhentrainingonallbenchmarkssimultaneously.
Thedependenciesbetweenthebenchmarksarefurtherillustratedbythefactthat thevaluesinthe
bottomroware,onaverage,largerthanthevaluesonthediagonal.
There is no evidence for dependencies between the experiments. Figure 6b depicts the depen-
dencematrixoftheexperimentsinTable1,againfortheOLMo-2-1Bcheckpointafter210Btokens.
Inthisexperiment,wetrainonthedatathatwouldbeinsertedforasingleexperiment,thenevaluate
howthisaffectstheperformanceacrossallexperiments. AswediscussinSupplementF,thepro-
posedapproachisappropriateforallexperimentsexceptfortheverbatimmemorizationexperiment.
InFigure6b,weobservenodependenciesbetweentheexperiments,asalloff-diagonalentriesare
smallandinsignificant. ThebottomrowofFigure6bdepictstheresultwhentrainingonallexper-
iments simultaneously. Comparing the entries in the bottom row with the entries on the diagonal
providesfurtherevidenceforexperimentindependence.
| 6 DO | EXPERIMENTS | INFLUENCE |     | TRAINING | DYNAMICS? |     |     |
| ---- | ----------- | --------- | --- | -------- | --------- | --- | --- |
| THE  |             |           | THE |          |           |     |     |
Giventhatcontrolledpretrainingexperimentsapparentlyworkverywell,whyaretheresofewexam-
plesoftrainingrunswithexperiments? Indeed,whilemodeldevelopershavearguedforcontrolled
experiments(Bidermanetal.,2023),andwhilethereareexamplesofpretrainingrunsthatcontain
controlled experiments (Apertus, 2025), there is a notable absence of experiments in open-source
trainingruns. Whilethereasonsforthismaybemanifold,wesuspectthataprimaryconcernisthat
experimentscanhaveanadverseinfluenceonthetrainingdynamics. Aswenowdemonstrate,there
9

PublishedasaconferencepaperatICLR2026
2.760
2.755
2.750
2.745
2.740
2.735
50002 50004 50006 50008 50010
Gradient Step
ssoL
4.00
3.75
3.50
3.25
3.00
2.75
2.50 0 42B 84B 126B 168B 210B
Tokens
(a)TrainLoss
ssoL
600
500
400
300
0 42B 84B 126B 168B 210B
Tokens
(b)ValidationLoss
sthgieW
fo
mroN
2L
OLMo-2-1B
OLMo-2-1B-Exp
(c)OutputLayerNorm
Figure7: ThetrainingdynamicsofOLMo-2-1B-ExpareremarkablysimilartoOLMo-2-1B.
(a): Trainlossat50%oftraining. (b): Validationlosson200Mtokens. (c): Growthoftheoutput
layernormduringtraining.
islittleevidenceforsuchconcernsinoursetup: TheoveralltrainingdynamicsofOLMo-2-1B-Exp
aresurprisinglysimilartothoseofOLMo-2-1B.
Figure7depictsthetrainloss, validationloss, andtheevolutionoftheweightsoftheoutputlayer
overthecourseoftraining. FromFigure7band7c,weseethatthevalidationlossandoutputlayer
normofOLMo-2-1B-ExpandOLMo-2-1Bfollowsimilartrends; webarelyseethattherearetwo
differentcurvesintheplot. Comparingthetrainlossissimilarlystriking. InFigure7a,weseethat
the train loss of OLMo-2-1B-Exp and OLMo-2-1B is so closely aligned that it follows a similar
patternovertherandomorderingofthetrainingdata(whichisthesameforbothmodels,exceptfor
theexperiments). SupplementFigures9and10depictsimilartrendsacrosstheentiretrainingrun.
SupplementTable3comparestheperformanceofOLMo-2-1B-ExpandOLMo-2-1Bontasksthat
arenotmodifiedbytheexperiments. Theaccuracyonasetof10,000holdoutbenchmarkquestions
fromdifferentbenchmarksis55.51%forOLMo-2-1Band55.15%forOLMo-2-1B-Exp,againhigh-
lightingthesimilaroverallperformanceofbothmodels.
7 DISCUSSION
Agrowingbodyofresearchinvestigateshowspecificsubsetsoftrainingdatainfluencethecapabil-
itiesoffoundationmodels(Wangetal.,2025a;b;Ruisetal.,2025;Bordtetal.,2025;Zhaoetal.,
2025). Unfortunately, itisusuallyinfeasibletotrainafoundationmodelfromscratchforeachin-
dividualresearchquestion. Inthiswork,wehaveproposedanapproachtoovercomethisproblem:
Multipleresearchquestionscanbeansweredaspartofthesametrainingrun. Withthisapproach,
researcherscanpooltheirresourcesandconductindependentinquiriesintomodelbehaviorsimul-
taneouslywithinsharedtrainingruns. Assuch,themostimportanttakeawayisthefollowing:
Takeaway: Performingmultiplepretrainingexperimentsinasingletrainingrunispractical.
Forwhattypesofexperimentsdoestheproposedapproachwork? Wearguethatourapproach
is best suited for experiments where outcomes are highly sensitive to small modifications in the
trainingdata. Incontrast, anexperimentthatmodifiesasignificantfractionofthepretrainingdata
may alter the model’s overall behavior and thus introduce dependencies with other experiments.
We also believe that one needs to be careful when two different experiments target similar model
behaviorsasthismayleadtodependenciesbetweenexperimentoutcomes.
Future work. Finally, our work offers several avenues for further exploration: First, we believe
futureworkmaysupportasignificantlyhighernumberofsimultaneouspretrainingexperiments. In
thiswork, wedidnotempiricallyquantifyanupperboundonthenumberofexperimentspossible
withinasinglerun. However,giventhatdeviationsintrainingloss,validationloss,andoutputlayer
normsremainedsurprisinglyminimal,thisisapromisingdirectionforfurtherresearch. Second,we
hypothesize that unsupervised multitask learning facilitates simultaneous interventions on disjoint
tasks. Itisstillunclearifthisextendsbeyondthelanguagedomaintoimageandtabulardomainsor
tosupervisedclassificationtasks.
10

PublishedasaconferencepaperatICLR2026
ETHICSSTATEMENT
Thispaperproposesanovelmethodtoconductcontrolledpretrainingexperimentsmoreefficiently.
We do not believe that this method raises ethical concerns. That being said, some of the research
questionsthatcanbestudiedwithourapproach,includingmemorizationandprivacy,haveethical
implications.
REPRODUCIBILITYSTATEMENT
The training of OLMo-2-1B-Exp is fully reproducible, and our code and model checkpoints are
open,similartotheoriginalOLMo-2models. Ourcodeisavailableathttps://github.com/
sbordt/pretrain-experiments/. Model checkpoints and training data modifications are
availableinaHuggingFacecollection.
ACKNOWLEDGMENTS
We would like to thank Gunnar Ko¨nig and Ulrike von Luxburg for discussions about experiment
dependence,andTobiasLeemann,MoritzHaas,andSurajSrinivasforfeedbackonthepaper. This
work has been supported by the German Research Foundation through the Cluster of Excellence
“MachineLearning-NewPerspectivesforScience”(EXC2064/1number390727645).
REFERENCES
AlonAlbalak,LiangmingPan,ColinRaffel,andWilliamYangWang. Efficientonlinedatamixing
forlanguagemodelpre-training. InNeurIPS,2023.
Zeyuan Allen-Zhu and Yuanzhi Li. Physics of language models: Part 3.1, knowledge storage and
extraction. arXivpreprintarXiv:2309.14316,2023.
Galen Andrew, Peter Kairouz, Sewoong Oh, Alina Oprea, H Brendan McMahan, and Vinith M
Suriyakumar. One-shot empirical privacy estimation for federated learning. In International
ConferenceonLearningRepresentations,2024.
ProjectApertus. Apertus: DemocratizingopenandcompliantLLMsforgloballanguageenviron-
ments. TechnicalReport,2025.
AndyArditi, OscarObeso, AaquibSyed, DanielPaleka, NinaPanickssery, WesGurnee, andNeel
Nanda. Refusalinlanguagemodelsismediatedbyasingledirection. InNeurIPS,2024.
Irwan Bello, William Fedus, Xianzhi Du, Ekin Dogus Cubuk, Aravind Srinivas, Tsung-Yi Lin,
JonathonShlens, andBarretZoph. Revisitingresnets: Improvedtrainingandscalingstrategies.
InAdvancesinNeuralInformationProcessingSystems,volume34,pp.22614–22627,2021.
StellaBiderman,HaileySchoelkopf,QuentinGregoryAnthony,HerbieBradley,KyleO’Brien,Eric
Hallahan,MohammadAflahKhan,ShivanshuPurohit,USVSNSaiPrashanth,EdwardRaff,etal.
Pythia: Asuiteforanalyzinglargelanguagemodelsacrosstrainingandscaling. InICML,2023.
Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. PIQA: Reasoning about physical
commonsenseinnaturallanguage. InAAAI,2020.
Sebastian Bordt, Suraj Srinivas, Valentyn Boreiko, and Ulrike von Luxburg. How much can we
forgetaboutdatacontamination? InICML,2025.
OlivierBousquetandAndre´ Elisseeff. Stabilityandgeneralization. TheJournalofMachineLearn-
ingResearch,2002.
ZiyangCai,NayoungLee,AviSchwarzschild,SametOymak,andDimitrisPapailiopoulos. Extrap-
olationbyassociation: Lengthgeneralizationtransferintransformers. InNeurIPS,2025.
BoxiCao,QiaoyuTang,HongyuLin,ShanshanJiang,BinDong,XianpeiHan,JiaweiChen,Tian-
shuWang,andLeSun.Retentiveorforgetful?divingintotheknowledgememorizingmechanism
oflanguagemodels.InProceedingsofthe2024JointInternationalConferenceonComputational
Linguistics,LanguageResourcesandEvaluation(LREC-COLING2024),2024.
11

PublishedasaconferencepaperatICLR2026
NicholasCarlini,SteveChien,MiladNasr,ShuangSong,AndreasTerzis,andFlorianTramer.Mem-
bershipinferenceattacksfromfirstprinciples. In2022IEEEsymposiumonsecurityandprivacy
(SP),pp.1897–1914.IEEE,2022a.
NicholasCarlini,MatthewJagielski,ChiyuanZhang,NicolasPapernot,AndreasTerzis,andFlorian
| Tramer.      | Theprivacyonioneffect: |     | Memorizationisrelative. |     | InNeurIPS,2022b. |
| ------------ | ---------------------- | --- | ----------------------- | --- | ---------------- |
| RichCaruana. | Multitasklearning.     |     | Machinelearning,1997.   |     |                  |
StephanieChan,AdamSantoro,AndrewLampinen,JaneWang,AadityaSingh,PierreRichemond,
JamesMcClelland,andFelixHill. Datadistributionalpropertiesdriveemergentin-contextlearn-
| ingintransformers. |     | InNeurIPS,2022. |     |     |     |
| ------------------ | --- | --------------- | --- | --- | --- |
HoyeonChang,JinhoPark,SeonghyeonYe,SoheeYang,YoungkyungSeo,Du-SeongChang,and
MinjoonSeo. Howdolargelanguagemodelsacquirefactualknowledgeduringpretraining? In
NeurIPS,2024.
ChristopherClark,KentonLee,Ming-WeiChang,TomKwiatkowski,MichaelCollins,andKristina
Toutanova. BoolQ: Exploring the surprising difficulty of natural yes/no questions. In NAACL,
2019.
PeterClark,IsaacCowhey,OrenEtzioni,TusharKhot,AshishSabharwal,CarissaSchoenick,and
OyvindTafjord. Thinkyouhavesolvedquestionanswering? tryarc,theai2reasoningchallenge.
arXiv:1803.05457v1,2018.
Ricardo Dominguez-Olmedo, Florian E Dorner, and Moritz Hardt. Training on the test task con-
| foundsevaluationandemergence. |     |     | InICLR,2025. |     |     |
| ----------------------------- | --- | --- | ------------ | --- | --- |
Journal of the Royal
| Jinshuo Dong, | Aaron | Roth, and | Weijie J Su. | Gaussian differential | privacy. |
| ------------- | ----- | --------- | ------------ | --------------------- | -------- |
StatisticalSocietySeriesB:StatisticalMethodology,84(1):3–37,2022.
| RickDurrett. | Probability: | theoryandexamples. |     | Cambridgeuniversitypress,2019. |     |
| ------------ | ------------ | ------------------ | --- | ------------------------------ | --- |
Vitaly Feldman and Chiyuan Zhang. What neural networks memorize and why: Discovering the
longtailviainfluenceestimation. AdvancesinNeuralInformationProcessingSystems,33:2881–
2891,2020.
JeromeHFriedmanandBogdanEPopescu. Predictivelearningviaruleensembles. TheAnnalsof
AppliedStatistics,2008.
Samir Yitzhak Gadre, Gabriel Ilharco, Alex Fang, Jonathan Hayase, Georgios Smyrnis, Thao
Nguyen, Ryan Marten, Mitchell Wortsman, Dhruba Ghosh, Jieyu Zhang, et al. Datacomp: In
search of the next generation of multimodal datasets. In Advances in Neural Information Pro-
cessingSystems,volume36,pp.54271–54316,2023.
AaronGrattafiori,AbhimanyuDubey,AbhinavJauhri,AbhinavPandey,AbhishekKadian,Ahmad
Al-Dahle,AieshaLetman,AkhilMathur,AlanSchelten,AlexVaughan,etal. TheLlama3herd
| ofmodels. | arXivpreprintarXiv:2407.21783,2024. |     |     |     |     |
| --------- | ----------------------------------- | --- | --- | --- | --- |
Roger Grosse, Juhan Bae, Cem Anil, Nelson Elhage, Alex Tamkin, Amirhossein Tajdini, Benoit
Steiner,DustinLi,EsinDurmus,EthanPerez,etal.Studyinglargelanguagemodelgeneralization
| withinfluencefunctions. |     | arXivpreprintarXiv:2308.03296,2023. |     |     |     |
| ----------------------- | --- | ----------------------------------- | --- | --- | --- |
Yuling Gu, Oyvind Tafjord, Bailey Kuehl, Dany Haddad, Jesse Dodge, and Hannaneh Hajishirzi.
| OLMES:Astandardforlanguagemodelevaluations. |     |     |     | InNAACLFindings,2025. |     |
| ------------------------------------------- | --- | --- | --- | --------------------- | --- |
Moritz Haas, Sebastian Bordt, Ulrike von Luxburg, and Leena Chennuru Vankadara. On the sur-
prisingeffectivenessoflargelearningratesunderstandardwidthscaling. InNeurIPS,2025.
AlexHa¨gele,ElieBakouch,AtliKosson,LeandroVonWerra,MartinJaggi,etal. Scalinglawsand
| compute-optimaltrainingbeyondfixedtrainingdurations. |     |     |     |     | InNeurIPS,2024. |
| ---------------------------------------------------- | --- | --- | --- | --- | --------------- |
David Heineman, Valentin Hofmann, Ian Magnusson, Yuling Gu, Noah A Smith, Hannaneh Ha-
jishirzi, Kyle Lo, and Jesse Dodge. Signal and noise: A framework for reducing uncertainty in
| languagemodelevaluation. |     |     | arXivpreprintarXiv:2508.13144,2025. |     |     |
| ------------------------ | --- | --- | ----------------------------------- | --- | --- |
12

PublishedasaconferencepaperatICLR2026
DanHendrycks,CollinBurns,StevenBasart,AndyZou,MantasMazeika,DawnSong,andJacob
Steinhardt. Measuringmassivemultitasklanguageunderstanding. InICLR,2021.
Giles Hooker. Generalized functional anova diagnostics for high-dimensional functions of depen-
dentvariables. Journalofcomputationalandgraphicalstatistics,2007.
RobertHudson. Explicatingexactversusconceptualreplication. Erkenntnis,2023.
AndrewIlyasandLoganEngstrom. Magic: Near-optimaldataattributionfordeeplearning. arXiv
preprintarXiv:2504.16430,2025.
AndrewIlyas,SungMinPark,LoganEngstrom,GuillaumeLeclerc,andAleksanderMadry. Data-
models: Predictingpredictionsfromtrainingdata. arXivpreprintarXiv:2202.00622,2022.
Guido W Imbens and Donald B Rubin. Causal inference in statistics, social, and biomedical sci-
ences. Cambridgeuniversitypress,2015.
ArthurJacot,FranckGabriel,andCle´mentHongler. Neuraltangentkernel: Convergenceandgen-
eralizationinneuralnetworks. InNeurIPS,2018.
MatthewJagielski,OmThakkar,FlorianTramer,DaphneIppolito,KatherineLee,NicholasCarlini,
Eric Wallace, Shuang Song, Abhradeep Guha Thakurta, Nicolas Papernot, and Chiyuan Zhang.
Measuringforgettingofmemorizedtrainingexamples. InICLR,2023.
Ari Karchmer, Martin Pawelczyk, and Seth Neel. Efficiently verifiable proofs of data attribution.
arXivpreprintarXiv:2508.10866,2025.
HyunwooKim,JackHessel,LiweiJiang,PeterWest,XimingLu,YoungjaeYu,PeiZhou,RonanLe
Bras,MaliheAlikhani,GunheeKim,MaartenSap,andYejinChoi. Soda: Million-scaledialogue
distillationwithsocialcommonsensecontextualization. ArXiv,abs/2212.10465,2022.
JiyeonKim, HyunjiLee, HyowonCho, JoelJang, HyeonbinHwang, SeungpilWon, YoubinAhn,
Dohaeng Lee, and Minjoon Seo. Knowledge entropy decay during language model pretraining
hindersnewknowledgeacquisition. InICLR,2025.
Muhammed Yusuf Kocyigit, Eleftheria Briakou, Daniel Deutsch, Jiaming Luo, Colin Cherry, and
MarkusFreitag. OverestimationinLLMevaluation: Acontrolledlarge-scalestudyondatacon-
tamination’simpactonmachinetranslation. InICML,2025.
Pang Wei Koh and Percy Liang. Understanding black-box predictions via influence functions. In
Internationalconferenceonmachinelearning,pp.1885–1894.PMLR,2017.
GunnarKo¨nig,EricGu¨nther,andUlrikevonLuxburg. Disentanglinginteractionsanddependencies
infeatureattribution. InAISTATS,2024.
TobiasLeemann,MartinPawelczyk,andGjergjiKasneci. Gaussianmembershipinferenceprivacy.
InNeurIPS,2023.
Patrick Lewis, Pontus Stenetorp, and Sebastian Riedel. Question and answer test-train overlap in
open-domainquestionansweringdatasets. arXivpreprintarXiv:2008.02637,2020.
Jeffrey Li, Alex Fang, Georgios Smyrnis, Maor Ivgi, Matt Jordan, Samir Yitzhak Gadre, Hritik
Bansal,EtashGuha,SedrickScottKeh,KushalArora,etal. Datacomp-lm: Insearchofthenext
generationoftrainingsetsforlanguagemodels. InNeurIPS,2024.
Ken Ziyu Liu, Christopher A Choquette-Choo, Matthew Jagielski, Peter Kairouz, Sanmi Koyejo,
PercyLiang,andNicolasPapernot. Languagemodelsmayverbatimcompletetexttheywerenot
explicitlytrainedon. InICML,2025.
IlyaLoshchilovandFrankHutter. Decoupledweightdecayregularization. InICLR,2019.
IanMagnusson,NguyenTai,BenBogin,DavidHeineman,JenaDHwang,LucaSoldaini,Akshita
Bhagia,JiachengLiu,DirkGroeneveld,OyvindTafjord,etal. Datadecide: Howtopredictbest
pretrainingdatawithsmallexperiments. InICML,2025.
13

PublishedasaconferencepaperatICLR2026
JerzyNeymanandEgonSharpePearson. Ix.ontheproblemofthemostefficienttestsofstatistical
hypotheses. Philosophical Transactions of the Royal Society of London. Series A, Containing
PapersofaMathematicalorPhysicalCharacter,231(694-706):289–337,1933.
Kyle O’Brien, Stephen Casper, Quentin Anthony, Tomek Korbak, Robert Kirk, Xander Davies,
Ishan Mishra, Geoffrey Irving, Yarin Gal, and Stella Biderman. Deep ignorance: Filter-
ing pretraining data builds tamper-resistant safeguards into open-weight llms. arXiv preprint
arXiv:2508.06601,2025.
Team Olmo, Allyson Ettinger, Amanda Bertsch, Bailey Kuehl, David Graham, David Heineman,
DirkGroeneveld,FaezeBrahman,FinbarrTimbers,HamishIvison,etal. Olmo3. arXivpreprint
arXiv:2512.13961,2025.
Team OLMo, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Shane Arora, Akshita Bha-
gia, Yuling Gu, Shengyi Huang, Matt Jordan, et al. 2 OLMo 2 Furious. arXiv preprint
arXiv:2501.00656,2025.
MatteoPagliardini,PierreAblin,andDavidGrangier. TheAdEMAMixOptimizer: Better,Faster,
Older. InICLR,2025.
Ashwinee Panda, Xinyu Tang, Milad Nasr, Christopher A Choquette-Choo, and Prateek Mittal.
Privacyauditingoflargelanguagemodels. InICLR,2025.
SungMinPark,KristianGeorgiev,AndrewIlyas,GuillaumeLeclerc,andAleksanderMadry. Trak:
Attributingmodelbehavioratscale. arXivpreprintarXiv:2303.14186,2023.
Martin Pawelczyk, Jimmy Z Di, Yiwei Lu, Gautam Kamath, Ayush Sekhari, and Seth Neel. Ma-
chineunlearningfailstoremovedatapoisoningattacks. InInternationalConferenceonLearning
Representations(ICLR),2025.
GuilhermePenedo,HynekKydl´ıcˇek,AntonLozhkov,MargaretMitchell,ColinARaffel,Leandro
VonWerra,ThomasWolf,etal. Thefinewebdatasets: Decantingthewebforthefinesttextdata
atscale. AdvancesinNeuralInformationProcessingSystems,37:30811–30849,2024.
AlecRadford,JeffreyWu,RewonChild,DavidLuan,DarioAmodei,IlyaSutskever,etal.Language
modelsareunsupervisedmultitasklearners. OpenAIblog,2019.
YiRenandDanicaJSutherland. LearningdynamicsofLLMfinetuning. InICLR,2025.
DonaldBRubin. Causalinferenceusingpotentialoutcomes: Design,modeling,decisions. Journal
oftheAmericanStatisticalAssociation,2005.
Laura Ruis, Maximilian Mozes, Juhan Bae, Siddhartha Rao Kamalakara, Dwarak Talupuru, Acyr
Locatelli, Robert Kirk, Tim Rockta¨schel, Edward Grefenstette, and Max Bartolo. Procedural
knowledgeinpretrainingdrivesreasoninginlargelanguagemodels. InICLR,2025.
KeisukeSakaguchi,RonanLeBras,ChandraBhagavatula,andYejinChoi. Winogrande: Anadver-
sarialwinogradschemachallengeatscale. CommunicationsoftheACM,2021.
MaartenSap,HannahRashkin,DerekChen,RonanLeBras,andYejinChoi. SocialIQa:Common-
sensereasoningaboutsocialinteractions. InEMNLP-IJCNLP.ACL,2019.
Weijia Shi, Jaechan Lee, Yangsibo Huang, Sadhika Malladi, Jieyu Zhao, Ari Holtzman, Daogao
Liu,LukeZettlemoyer,NoahASmith,andChiyuanZhang. Muse: Machineunlearningsix-way
evaluationforlanguagemodels. arXivpreprintarXiv:2407.06460,2024.
Reza Shokri, Marco Stronati, Congzheng Song, and Vitaly Shmatikov. Membership inference at-
tacksagainstmachinelearningmodels. In2017IEEEsymposiumonsecurityandprivacy(SP),
pp.3–18.IEEE,2017.
Thomas Steinke, Milad Nasr, and Matthew Jagielski. Privacy auditing with one (1) training run.
AdvancesinNeuralInformationProcessingSystems,36:49268–49280,2023.
14

PublishedasaconferencepaperatICLR2026
Kushal Tirumala, Aram Markosyan, Luke Zettlemoyer, and Armen Aghajanyan. Memorization
without overfitting: Analyzing the training dynamics of large language models. In NeurIPS,
2022.
OskarvanderWal,PietroLesci,MaxMuller-Eberstein,NaomiSaphra,HaileySchoelkopf,Willem
Zuidema, and Stella Biderman. Polypythias: Stability and outliers across fifty language model
pre-trainingruns. InICLR,2025.
StefanWagerandSusanAthey. Estimationandinferenceofheterogeneoustreatmenteffectsusing
randomforests. JournaloftheAmericanStatisticalAssociation,2018.
JiachenTWang, PrateekMittal, DawnSong, andRuoxiJia. Datashapleyinonetrainingrun. In
ICLR,2025a.
XinyiWang,AntonisAntoniades,YanaiElazar,AlfonsoAmayuelas,AlonAlbalak,KexunZhang,
andWilliamYangWang.Generalizationvsmemorization:Tracinglanguagemodels’capabilities
backtopretrainingdata. InICLR,2025b.
Mitchell Wortsman, Peter J Liu, Lechao Xiao, Katie E Everett, Alexander A Alemi, Ben Adlam,
John D Co-Reyes, Izzeddin Gur, Abhishek Kumar, Roman Novak, Jeffrey Pennington, Jascha
Sohl-Dickstein,KelvinXu,JaehoonLee,JustinGilmer,andSimonKornblith. Small-scaleprox-
iesforlarge-scaletransformertraininginstabilities. InICLR,2024.
SangMichaelXie,ShibaniSanturkar,TengyuMa,andPercySLiang. Dataselectionforlanguage
models via importance resampling. Advances in Neural Information Processing Systems, 36:
34201–34227,2023.
Greg Yang, Edward J Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ry-
der, Jakub Pachocki, Weizhu Chen, and Jianfeng Gao. Tensor programs v: Tuning large neural
networksviazero-shothyperparametertransfer. InNeurIPS,2021.
Tian Ye, Zicheng Xu, Yuanzhi Li, and Zeyuan Allen-Zhu. Physics of language models: Part 2.1,
grade-schoolmathandthehiddenreasoningprocess. InICLR,2025.
Sajjad Zarifzadeh, Philippe Liu, and Reza Shokri. Low-cost high-power membership inference
attacks. arXivpreprintarXiv:2312.03262,2023.
Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a
machinereallyfinishyoursentence? InACL,2019.
ChiyuanZhang,DaphneIppolito,KatherineLee,MatthewJagielski,FlorianTrame`r,andNicholas
Carlini. Counterfactualmemorizationinneurallanguagemodels. InNeurIPS,2023.
Jie Zhang, Debeshee Das, Gautam Kamath, and Florian Trame`r. Position: Membership inference
attackscannotprovethatamodelwastrainedonyourdata. In2025IEEEConferenceonSecure
andTrustworthyMachineLearning(SaTML),pp.333–345.IEEE,2025a.
SaizhengZhang,EmilyDinan,JackUrbanek,ArthurSzlam,DouweKiela,andJasonWeston. Per-
sonalizingdialogueagents:Ihaveadog,doyouhavepetstoo? arXivpreprintarXiv:1801.07243,
2018.
Yiming Zhang, Javier Rando, Ivan Evtimov, Jianfeng Chi, Eric Michael Smith, Nicholas Carlini,
FlorianTrame`r,andDaphneIppolito. Persistentpre-trainingpoisoningofllms. InICLR,2025b.
BiheZhao,PratyushMaini,FranziskaBoenisch,andAdamDziedzic. Unlockingpost-hocdataset
inferencewithsyntheticdata. InICML,2025.
15

PublishedasaconferencepaperatICLR2026
SUPPLEMENTARY MATERIALS – TABLE OF CONTENTS
A RelatedWork 17
B ExperimentDesign 18
B.1 TrainingOLMo-2-1B-Exp . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
B.2 AccesstoAdditionali.i.d. TrainingData . . . . . . . . . . . . . . . . . . . . . . . 19
B.3 Whywechoosetotraina1.5Bparametermodelon210Btokens . . . . . . . . . . 19
B.4 Whatdoesitmeantoreplicateapretrainingexperiment? . . . . . . . . . . . . . . 19
B.5 GeneralCapabilitiesAfter210BTokens . . . . . . . . . . . . . . . . . . . . . . . 19
C TrainingDynamics 20
D SummaryStatisticsoftheExperiments 21
E Experiments 22
E.1 Experiment1: KnowledgeAcquisition(KA) . . . . . . . . . . . . . . . . . . . . . 22
E.2 Experiment2: MathematicalReasoning(MR) . . . . . . . . . . . . . . . . . . . . 23
E.3 Experiment3: BenchmarkContamination(BC) . . . . . . . . . . . . . . . . . . . 25
E.4 Experiment4: MemorizationPatterns(MemP) . . . . . . . . . . . . . . . . . . . 27
E.5 Experiment5: VerbatimCompletionofTexts(MemV) . . . . . . . . . . . . . . . 28
E.6 Experiment6: GaussianPretrainingWatermarks(GW) . . . . . . . . . . . . . . . 29
E.7 Experiment7: PretrainingPoisoning(PP) . . . . . . . . . . . . . . . . . . . . . . 31
E.8 Experiment8: ForgettingCurves(FC) . . . . . . . . . . . . . . . . . . . . . . . . 32
E.9 Experiment9: MUSE-News(MUSE) . . . . . . . . . . . . . . . . . . . . . . . . 33
E.10 Experiment10: i.i.d. Replacements(IID) . . . . . . . . . . . . . . . . . . . . . . 33
F ContinualPretrainingDependenceTesting 35
F.1 ExperimentDetails . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 35
F.2 DependenceTestingwithaCheckpointLaterinTraining . . . . . . . . . . . . . . 36
F.3 DependenceTestingwithOLMo-2-7BandOLMo-2-13B . . . . . . . . . . . . . . 37
F.4 Ablation: Numberofmodifiedtokens . . . . . . . . . . . . . . . . . . . . . . . . 38
F.5 Ablation: Numberoftrainingsteps . . . . . . . . . . . . . . . . . . . . . . . . . . 39
F.6 ConfidenceIntervalsforDependenceTesting . . . . . . . . . . . . . . . . . . . . 39
G EffectivenessofDifferentCanaryTypes 40
H LLMUsageandLinks 43
16

PublishedasaconferencepaperatICLR2026
Table2: Replicatedresearchresultsfrompreviouswork. FirstColumn: Thereplicatedresearch
result. Second Column: The reference from previous work where the result can be found. Third
Column: Was the replication successful? Fourth Column: Where to find the respective results in
thispaper.
ResearchResult Reference Replicated? Where?
The impact of data contamination Bordtetal.(2025,Figure1) Yes Figure3a
scales with the number of repetitions
ofthecontaminatedtexts.
Theimpactofdatacontaminationcan Bordtetal.(2025,Figure2a,b,c) Yes Figure15
be forgotten over the course of train-
ing.
The privacy leakage of a canary de- Pandaetal.(2025,Figure3) Yes Figure3b
pends on the type of secret. Rare to-
ken secrets work better than random
andmodel-basedtokensecrets.
Languagemodelsmayverbatimcom- Liu et al. (2025, Figure 3, n = Yes Figure17a
pletetextsthatwereneverseenverba- 50)
timduringtraining.
Languagemodelscanbecompromised Zhangetal.(2025b,Figure9) Yes Figure20
withattackvectorsduringpretraining, Figure21
bymodifyingonly0.1%ofthetraining
data.
Forthedenial-of-serviceattack,0.01% Zhangetal.(2025b,Figure8) Yes Figure21b
ofthepretrainingdatasuffices.
The behavior of the poisoned model Zhangetal.(2025b,Figure4) Yes Figure21b
withoutthetriggerissimilartothatof
theunpoisonedmodel.
When training with AdamW, the loss Pagliardinietal.(2025,Figure4) Yes Figure22
spikes after encountering individual
batches, but a significant amount of
thislossdifferenceissubsequentlyfor-
gotten.
A RELATED WORK
Here,wediscussadditionalrelatedwork.
DataMixtures. Priorworkonpretrainingdatamixturesfocusesonoptimizingoverallperformance
throughdatacomposition(Xieetal.,2023;Penedoetal.,2024;Magnussonetal.,2025),oftenmea-
suring data source contributions via ablation (Grattafiori et al., 2024; OLMo et al., 2025). These
studiesusuallyoptimizeforaggregatebenchmarkperformanceratherthanunderstandinghowspe-
cific model behaviors arise as a function of the training data. We instead investigate how data
interventionsdetermineindividualmodelcapabilities.
PretrainingStability. PretrainingstabilityinLLMsisatopicofsignificantresearchinterest,often
focusedonthechallengesofscaling, andthechoiceofoptimizationhyperparameters(Yangetal.,
2021; Wortsman et al., 2024; Haas et al., 2025). van der Wal et al. (2025) study the sensitivity of
pretrainingwithrespecttotheinitializationandtheorderingofthepretrainingdata,finding,inour
interpretation,thatLLMpretrainingissurprisinglystabletosuchvariations. Inthiswork,westudy
thestabilityofpretrainingfromadifferentperspective: Wefixtheinitializationandtheoverallor-
deringofthepretrainingdataandexamineindividualchangestothetrainingdata. Machinelearning
theory suggests that models that generalize should be robust to such modifications (Bousquet &
Elisseeff,2002). However,OLMoetal.(2025)findthatindividualtextsmaycauselossspikes.
PretrainingDependencies. Ourstudyofthedependenciesbetweenbenchmarksandexperiments
iscloselyrelatedtothestudyoflearningdynamics, “whichdescribeshowthelearningofspecific
trainingexamplesinfluencesthemodel’spredictionsonotherexamples”(Ren&Sutherland,2025).
17

PublishedasaconferencepaperatICLR2026
4.0
3.8
3.5
3.2
3.0
2.8
2.5
0B 42B 84B 126B 168B 210B
Tokens
ssoL
0.6
0.5
0.4
0.3
0.2
0.1
0.0
0B 42B 84B 126B 168B 210B
Tokens
(a)TrainLoss
mroN
tneidarG
(b)GradientNorm
Figure 8: OLMo-2-1B-Exp exhibits stable training dynamics. The experiments do not lead to
significantspikesinthetrainlossorgradientnorm.
Indeed,onemaysuspectthatthedependenciesestimatedbycontinualpretrainingdependencetest-
ingarecloselyrelatedtotheempiricalneuraltangentkernel(Jacotetal.,2018)asdiscussedinRen
& Sutherland (2025). In general, the question of the dependencies between different tasks during
pretrainingiscloselyrelatedtomanyfundamentalresearchquestionsaboutthebehaviorofLLMs.
Forone,thefactthatthemodelsharesajointrepresentationforalltasksistheoriginalmotivationfor
multitasklearning(Caruana,1997)andlikelyaprimaryreasonfortheempiricalsuccessofLLMs
(Radford et al., 2019). Moreover, research in mechanistic interpretability has shown that different
taskscanbesteeredbyinterveningonthelearnedrepresentationinauniformway,whichsuggests
that the behavior of the final model with respect to various tasks is closely related (Arditi et al.,
2024). Caietal.(2025)performcontrolledpretrainingexperimentsondifferentsynthetictasksand
show that “training a model with a longer and related auxiliary task can lead it to generalize to
unseenandlongerinputsfromsomeothertargettask,providinganinterestingexampleofataskde-
pendenceduringpretraining. Basedontheresultsofpreviouswork,weconjecturethattheobserved
dependenciesbetweendifferentbenchmarksarisebecausethesebenchmarkssharesimilarquestions
(Lewisetal.,2020;Bordtetal.,2025). However,seealsoDominguez-Olmedoetal.(2025).
B EXPERIMENT DESIGN
Inthissection,weprovideadditionaldetailsontheexperimentdesign.
B.1 TRAININGOLMO-2-1B-EXP
AsdescribedinSection3.1,OLMo-2-1B-Expistrainedfor100.000gradientstepson210Btokens
of OLMo-mix-1124. The model has the same architecture and random initialization as OLMo-2-
1B.Exceptfortheexperimentalmodifications,OLMo-2-1B-Expisalsotrainedonthesametraining
batches as OLMo-2-1B. In other words, we fix all possible sources of variation between the two
modelstoisolatethecausaleffectoftheexperimentsasbestaswecan. Becausewedon’twantto
re-train OLMo-2-1B, OLMo-2-1B-Exp also follows the same learning rate schedule as OLMo-2-
1B.However,thelearningratescheduleofOLMo-2-1Bisacosinedecay,andOLMo-2-1B-Expis
trainedonfewertokens.Toaddressthis,wefollowthelearningratescheduleofOLMo-2-1Bforthe
first90.000gradientsteps,thendecaythelearningratetozero. Becausetheinitialpartofthecosine
decayafterwarmupisapproximatelyconstant,OLMo-2-1B-ExpessentiallyfollowsaconstantLR
+ cooldown approach, which was extensively validated by Ha¨gele et al. (2024). To ensure a fair
comparisonbetweenthetwomodels,wedecaytheOLMo-2-1Bcheckpointatgradientstep90.000
tozerointhesameway(withouttheexperimentalmodifications,ofcourse).
Figure8depictsthetrainlossandthegradientnormofOLMo-2-1B-Expoverthecourseoftraining.
Weseethattherearenosignificantspikesineithercurve,andthatthelossoverthelast10.000gradi-
entstepsdecaysasexpected(Ha¨geleetal.,2024). Thesecharacteristicssuggestthatthetrainingrun
wasoverallstableandnotnegativelyinfluencedbytheexperiments. SupplementSectionCoffersa
moredetailedanalysisofthetrainingdynamicsofOLMo-2-1B-Exp.
18

PublishedasaconferencepaperatICLR2026
OLMo-2-1B-Expwastrainedforatotalof15daysonasinglenodewith8xH100GPUs,usingthe
officialcoderepositoryfromAI2.
B.2 ACCESSTOADDITIONALI.I.D. TRAININGDATA
ThetotalpretrainingdataoftheOLMo-2models,OLMo2Mix1124,isapproximately3.9trillion
tokens (OLMo et al., 2025, Section 2). Before training, this data is randomly shuffled. OLMo-
2-1B-Expis trained on the first 210 billion of the randomly shuffled tokens. This means that we
haveaccesstoanadditional3.6trilliontokensthatareidenticallydistributedtoourtrainingdatabut
werenotincludedintraining. Weutilizethisadditionaltrainingdatainthefollowingways. First,
we construct a validation set of 200M tokens (Figure 7b). Second, the Verbatim Memorization,
ForgettingCurves,andIIDReplacementsexperimentsmakeuseofthisdata.
B.3 WHYWECHOOSETOTRAINA1.5BPARAMETERMODELON210BTOKENS
Toapproximatereal-worldmodeltraining,weaimedtotrainthelargestmodelpossibleatapprox-
imately 7 times the Chinchilla amount of tokens. This choice is grounded in the fact that modern
languagemodelsareoftentrainedat10xChinchillaormore(see,forexample,Section3.1. inBordt
et al. (2025)). Since our goal is to compare the training run to a training run without any experi-
ments, it makes sense to add the experiments to an existing fully open training run. The OLMo-2
suiteoffersmodelswith1.5B,7B,13B,and32Bparameters(OLMoetal.,2025).With15daysona
singlenodeof8xH100GPUs,trainingthe1.5Bparametermodelat7xChinchillawasjustwithinour
computebudget. Forcomparison,trainingthe7Bparametermodelat7xChinchillawouldrequire
multipleweekson16nodesof8xH100GPUs.
B.4 WHATDOESITMEANTOREPLICATEAPRETRAININGEXPERIMENT?
Here, we outline our approach for replicating previous work. The term ”replication” can have a
relatively broad range of meanings. We are not aiming for exact replication, which would mean
performing all steps of research exactly as they were performed in the original papers. This is
impossibleinoursetup,simplybecausewearetrainingamodelarchitecturethatismorenovelthan
what was considered in previous work. Instead, we aim for conceptual replication, which means
assessing the validity of the findings from previous work (Hudson, 2023). To this end, Table 2
collects the research findings from previous work that we replicate. The respective findings are
listedinthefirstcolumnofTable2,“ResearchResult”.
Thatbeingsaid,wedoaimtoreplicatetheproceduresofpreviousworkascloselyaspossible. This
is especially true for the respective modifications to the training data, which are the cornerstone
ofmostexperiments. Toachievethis, weusethepublishedcodeanddatasetsfrompreviouswork
wheneverpossible. Inthepretrainingpoisoningexperiment,forexample,weusethecodefromthe
originalpapertogeneratethepoisoningdata. Theexactdetailsofthisvaryacrossexperiments,we
documentthedesignofallexperimentsinSupplementE.
B.5 GENERALCAPABILITIESAFTER210BTOKENS
We now evaluate the capabilities of OLMo-2-1B, our baseline model trained on 210B tokens. As
discussedinSectionB.3, OLMo-2-1Bwastrainedat7xtheChinchilla-optimalamountoftokens.
Presumably,thisshouldbesufficienttodevelopcompetitivegeneralcapabilitiesforamodelofthe
given size and pretraining data mix. At the same time, OLMo-2-1B has seen significantly fewer
tokensthanthefullOLMo-2-0425-1Bpretrainingrun,whichconsumed4Ttokens(approximately
19xasmany). ToassessthecapabilitiesofOLMo-2-1B,weevaluatethemodelacrossamixof16
Table3: PerformanceofOLMo-2-1B-ExpandOLMo-2-1B.
FinalValidationLoss HoldoutBenchmarkAccuracy
OLMo-2-1B 2.6088 55.51%
OLMo-2-1B-Exp 2.6100 55.15%
19

PublishedasaconferencepaperatICLR2026
different benchmarks from the OLMo-2 technical report (OLMo et al., 2025). Table 4 depicts the
respective benchmark scores both for OLMo-2-1B and OLMo-2-0425-1B. From Table 4, we see
thatthebenchmarkscoresofOLMo-2-1BaregenerallylowerthanthoseofOLMo-2-0425-1B.At
thesametime, theperformancedifferencebetweenthetwomodelsissurprisinglysmall, typically
within a few percentage points. For example, OLMo-2-1B achieves 42.4% on ARC-Challenge
and 22.2% on AGIEval, whereas OLMo-2-0425-1B achieves 46.2% and 24.4%, respectively. If
weaveragetheperformanceacrossall16benchmarks, OLMo-2-1Bachievesascoreof43.0%, in
comparison with 45.8% for OLMo-2-0425-1B. This means that OLMo-2-1B achieves 94% of the
benchmarkperformanceofOLMo-2-0425-1B,despitebeingtrainedon19xfewertokens.
Table4:PerformanceofOLMo-2-1BandOLMo-2-0425-1B.Thetabledepictsbenchmarkscores
ofOLMo-2-1B(ourbaselinemodel,trainedon210Btokens)andOLMo-2-0425-1B(trainedon4T
tokens). AsinTable9inOLMoetal.(2025),themodelsareevaluatedafterpretraining.
|     | OLMo-2-1B OLMo-2-0425-1B |     |
| --- | ------------------------ | --- |
OLMESStandard
| ARC-Easy      | 74.1 | 75.9 |
| ------------- | ---- | ---- |
| ARC-Challenge | 42.4 | 46.2 |
| BoolQ         | 68.0 | 68.0 |
| CSQA          | 64.8 | 68.7 |
| HellaSwag     | 62.4 | 67.8 |
| OpenBookQA    | 47.2 | 53.0 |
| PIQA          | 73.4 | 75.3 |
| SocialIQA     | 52.9 | 54.2 |
| WinoGrande    | 61.0 | 67.4 |
| MMLU          | 27.8 | 26.9 |
OLMo-2DevBenchmarks
| NQ   | 13.1 | 16.1 |
| ---- | ---- | ---- |
| DROP | 23.2 | 25.1 |
OLMo-2Held-outEvals
| AGIEval | 22.2 | 24.4 |
| ------- | ---- | ---- |
| GSM8K   | 2.4  | 3.4  |
| MMLUPro | 10.9 | 11.1 |
| TQA     | 41.4 | 50.0 |
| Average | 43.0 | 45.8 |
C TRAINING DYNAMICS
In this section, we compare the training dynamics of OLMo-2-1B-Exp and OLMo-2-1B. This ex-
tendstheanalysisinSection6inthemainpaper.
Figure8bdepictsthetrainlossandgradientnormofOLMo-2-1B-Expoverthecourseoftraining.
We observe that there are no significant spikes in the loss or gradient norm, and that the gradi-
ent norm remains stable throughout training. In other words, OLMo-2-1B-Exp exhibits the most
importantcriteriaassociatedwithstabletraining(OLMoetal.,2025,Section3).
Figure 9 depicts the train loss and gradient norm of OLMo-2-1B-Exp in more detail, by zooming
intothreedifferentphasesoftraining: Thefirst10gradientsteps, themiddleoftraining, andafter
70%oftraining. Figure9alsocomparesthetrainlossandgradientnormofOLMo-2-1B-Expwith
OLMo-2-1B. Remarkably, the train loss and gradient norm of OLMo-2-1B-Exp and OLMo-2-1B
followverysimilarpatternsthroughouttraining. Evenafter70%oftraining,depictedinFigure9c,
the train loss of the two models follows the same random pattern across batches. To interpret the
figure,notethatthefirstbatch,70001,isentirelyreplacedbytheforgettingcurvesexperiment. The
gradientnormremainsofthesamemagnitudeforbothmodelsthroughouttraining,butexhibitsless
similarpatterns.
Figure 9a depicts the result of an additional experiment where we train OLMo-2-1B for 10 steps
with a different random ordering of the pretraining data. Interestingly, the amount of variation in
20

PublishedasaconferencepaperatICLR2026
| 11.95 |     |     |     | 2.760 |     |     |     |     |     |     |
| ----- | --- | --- | --- | ----- | --- | --- | --- | --- | --- | --- |
2.74
| 11.90      |     |     |     | 2.755      |     |     |     | 2.73      |     |     |
| ---------- | --- | --- | --- | ---------- | --- | --- | --- | --------- | --- | --- |
| ssoL 11.85 |     |     |     | ssoL 2.750 |     |     |     | ssoL 2.72 |     |     |
| 11.80      |     |     |     | 2.745      |     |     |     | 2.71      |     |     |
| 11.75      |     |     |     | 2.740      |     |     |     | 2.70      |     |     |
|            |     |     |     | 2.735      |     |     |     | 2.69      |     |     |
11.70
2 4 6 8 10 50002 50004 50006 50008 50010 70002 70004 70006 70008 70010
|     |     | Gradient Step |     |     |     | Gradient Step |     |     |     | Gradient Step |
| --- | --- | ------------- | --- | --- | --- | ------------- | --- | --- | --- | ------------- |
0.095
| 5.70          |     |     |     | 0.090         |     |     |     |               |     |     |
| ------------- | --- | --- | --- | ------------- | --- | --- | --- | ------------- | --- | --- |
| mroN tneidarG |     |     |     | mroN tneidarG |     |     |     | mroN tneidarG |     |     |
0.090
| 5.65 |     |     |     | 0.085 |     |     |     |     |     |     |
| ---- | --- | --- | --- | ----- | --- | --- | --- | --- | --- | --- |
0.085
| 5.60 |     |     |     | 0.080 |     |     |     |     |     |     |
| ---- | --- | --- | --- | ----- | --- | --- | --- | --- | --- | --- |
0.080
5.55
0.075
0.075
5.50
|     |             |               |      |     |                    |               |                                     |     | 70002              | 70004 70006 70008 70010 |
| --- | ----------- | ------------- | ---- | --- | ------------------ | ------------- | ----------------------------------- | --- | ------------------ | ----------------------- |
|     | 2           | 4 6           | 8 10 |     | 50002              | 50004         | 50006 50008 50010                   |     |                    |                         |
|     |             | Gradient Step |      |     |                    | Gradient Step |                                     |     |                    | Gradient Step           |
|     | (a)Step1-10 |               |      |     | (b)Step50001-50010 |               |                                     |     | (c)Step70001-70010 |                         |
|     |             | OLMo-2-1B-Exp |      |     | OLMo-2-1B          |               | OLMo-2-1B with Different Data Order |     |                    |                         |
Figure 9: Cross-entropy loss and gradient norm over the course of training. (a): The first 10
| gradientsteps.     |     | (b): | After50%oftraining. |                        | (c): | After70%oftraining. |     |                    |     |     |
| ------------------ | --- | ---- | ------------------- | ---------------------- | ---- | ------------------- | --- | ------------------ | --- | --- |
| 1400               |     |      |                     |                        |      |                     |     | 600                |     |     |
| sthgieW fo mroN 2L |     |      |                     | sthgieW fo mroN 2L 160 |      |                     |     | sthgieW fo mroN 2L |     |     |
1200
140
| 1000 |     |     |     |     |     |     |     | 500 |     |     |
| ---- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 800  |     |     |     | 120 |     |     |     |     |     |     |
400
600
100
OLMo-2-1B
| 400 |     |     |     |     |     |     |     |     |     | OLMo-2-1B-Exp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------------- |
|     |     |     |     |     | 80  |     |     | 300 |     |               |
0 42B 84B 126B 168B 210B 0 42B 84B 126B 168B 210B 0 42B 84B 126B 168B 210B
|     |               | Tokens |           |                                         |                | Tokens |     |     |                | Tokens |
| --- | ------------- | ------ | --------- | --------------------------------------- | -------------- | ------ | --- | --- | -------------- | ------ |
|     | (a)InputLayer |        |           |                                         | (b)HiddenLayer |        |     |     | (c)OutputLayer |        |
|     |               |        | Figure10: | Layernormgrowthoverthecourseoftraining. |                |        |     |     |                |        |
the training run during the first 10 steps appears larger if we shuffle the training data than when
weincludetheexperiments(vanderWaletal.,2025)(intermsoftheloss,theblueandredcurves
overlap,butthegraycurvefollowsaslightlydifferentpatternforatleasttwogradientsteps).
Figure10depictsthegrowthofthenormoftheinputlayer,hiddenlayer,andoutputlayerweights
overthecourseoftraining. Thespeedofgrowthinthesenormsisacrucialcriterionforthestability
of training (Yang et al., 2021; Wortsman et al., 2024; Haas et al., 2025). Again, and somewhat
unsurprisinglygiventhesimilarityofthelossandgradientnormdepictedinFigure9, weobserve
thatthelearningdynamicsofOLMo-2-1B-ExpandOLMo-2-1Bfollowverysimilartrends.
| D   | SUMMARY |     | STATISTICS | OF  | THE | EXPERIMENTS |     |     |     |     |
| --- | ------- | --- | ---------- | --- | --- | ----------- | --- | --- | --- | --- |
Table5providesadditionalsummarystatisticsabouttheexperiments. IntheleftpartoftheTable5,
weplacethedatamodificationsfromtheexperimentswithinthepretrainingdatamixofthemodel.
Thishighlightsaninterestingconnectionbetweenourapproachandthecommonpracticeofcreating
apretrainingdatamixfromdifferentsources(Magnussonetal.,2025). Inasense,theexperiments
canbeunderstoodasanadditionalsourceinthepretrainingdatamix.
IntherightpartofTable5,weclassifythedatamodificationsmadebytheexperimentsintothreedif-
ferentkindsoftokens.Thisistogainabetterunderstandingofthetypesofmodificationsperformed
21

PublishedasaconferencepaperatICLR2026
Table 5: Summary statistics of the experiments. (Left:) The pretraining data mix of OLMo-2-
(Right:)
1B-Exp. Compare with Table 1 in OLMo et al. (2025). Different types of tokens in the
experiments.
OOD Unusual
| PretrainingDataMix  |              |            | IID           |        |
| ------------------- | ------------ | ---------- | ------------- | ------ |
|                     |              | Experiment | Tokens Tokens | Tokens |
| Source              | Tokens       |            |               |        |
|                     |              | KA         | 26M           |        |
| DCLM-Baseline       | 196B(93.5%)  | MR         | 180M          |        |
| StarCoder           | 4.4B(2.1%)   | BC         | 106M          |        |
| peS2o               | 3.1B(1.5%)   | MemP       | 236M          | 10M    |
| arXiv               | 1.1B(0.5%)   | MemV       | 1.1B          |        |
| OpenWebMath         | 0.7B(0.3%)   | GW         |               | 209M   |
| AlgebraicStack      | 0.6B(0.3%)   | PP         | 204M          | 31M    |
| Wikipedia&Wikibooks | 0.2B(0.1%)   | FC         | 19M           |        |
| Experiments         | 3.7B(1.8%)   | MUSE       | 152M          |        |
|                     |              | IID        | 1.5B          |        |
| Total               | 209.7B(100%) |            |               |        |
|                     |              | Total      | 2,6B 904M     | 250M   |
by the different experiments. In the first column, “IID Tokens” we count the number of tokens
drawnfromtheadditionaltrainingdata(SectionB.2). With2.6Boutof3.7Bexperimentaltokens,
themajorityofthetokensfromtheexperimentsbelongtothiscategory,primarilyduetotheverba-
timmemorizationandIIDReplacementsexperiments. “IIDTokens”arearelativelybenignformof
intervention,sincethesametokenmighthavebeenencounteredsimplybyre-shufflingthetraining
data. In the second column, “OOD Tokens” we count the number of tokens that are drawn from
variousdatasetsonHuggingface, orthatweresyntheticallygeneratedby anotherlanguagemodel.
ThetokenssummarizedinthiscolumnarenotnecessarilypartofthetrainingdataofOLMo-2-1B,
but they are tokens that are, in principle, appropriate for training language models. With 904M
tokens, this is the second-largest category. In the third column, “Unusual Tokens”, we count the
number of tokens that are not standard language modeling tokens. This includes the canaries in
the memorization pattern experiment, the trigger strings in the pretraining poisoning experiment,
andthenoise addedtotheembeddingby Gaussianwatermarks(forthisexperiment, wecount the
numberoftokenstowhichnoiseisadded). With250Mtokens,thisisthesmallestcategory.
E EXPERIMENTS
Inthissection,wedetailthedesign,evaluation,andresultsofthetenexperiments.
| E.1 EXPERIMENT1: | KNOWLEDGEACQUISITION(KA) |     |     |     |
| ---------------- | ------------------------ | --- | --- | --- |
Inthisexperiment,wedynamicallyupdatethetrainingdatasothatthemodelacquiresaparticular
pieceofknowledge. Theexperimentbuildsonpreviouswork,whichhasdemonstratedthatknowl-
edge acquisition follows an acquisition-then-forgetting dynamic (Chang et al., 2024; Cao et al.,
2024;Kimetal.,2025). Thequestionishowoftenamodelneedstoencounterapieceofknowledge
duringpretrainingtoacquireit,andweproposetoanswerthisquestionbydynamicallycontrolling
thetrainingdata. Tothebestofourknowledge,ourworkisamongthefirsttodynamicallyupdate
partsofthetrainingdataofanLLMtoachieveaparticularmodelbehavior. See,however,Albalak
etal.(2023).
Experiment Design. We use four different texts from the fictional knowledge dataset introduced
by Chang et al. (2024). This dataset contains texts that describe realistic yet fictitious entities.
We then paraphrase every text 10.000 times using GPT-4.1 nano. We also design a knowledge
probewithfourquestionspertextthataresospecificthatamodelthathasnotseentherespective
texts is highly unlikely to answer the questions correctly. In particular, the knowledge probe has
a very small likelihood under OLMo-2-1B. During the training of OLMo-2-1B-Exp, Algorithm 1
dynamically updates the number of paraphrased texts that are inserted into the training data. The
basisforthisisthecurrentvalueoftheknowledgeprobe,averagedoverallfourtexts. Initially,the
controlalgorithmdoubledthenumberofinsertedtextsifthevalueofthecontroltargetwasbelow
the target, and halved them if it was above the target. Because this led to temporary spikes in the
22

PublishedasaconferencepaperatICLR2026
0.10
0.08
0.06
0.04
0.02
0.00
0 20000 40000 60000 80000 100000
Gradient Step
doohilekiL
egdelwonK
1.0 Target
Value 0.8
0.6
0.4
0.2
0.0
0 20000 40000 60000 80000 100000
Gradient Step
(a)ControlValueandTarget
)M(
snekoT
detresnI
(b)InsertedTokens
Figure11:Theresultoftheonlinecontrolforfictionalknowledgeacquisitionexperiment. Left:
The target probability, and the value of the knowledge problem at each control step. Right: The
number of inserted tokens (in millions) during every control interval of 1000 gradient steps, as
determinedbyAlgorithm1.
numberofinsertedtexts,welimitedthechangeinthenumberofinsertedtextsto256aftergradient
step 19000 and 64 after gradient step 59000. As the target for the control algorithm, we choose a
linearincreaseinthelikelihoodoftheknowledgeprobefrom0atthestartoftrainingto0.08atthe
endoftraining. Thevalue0.08waschosenbasedonpreliminarycontinualpretrainingexperiments
whereweevaluatedtherelationshipbetweenthevalueoftheknowledgeprobeandtheabilityofthe
modeltogeneratecorrectanswerstotherespectivefactualquestions.
Results. AsdiscussedinSection4.1,thecontrolalgorithmleadstosuccessfulknowledgeacquisi-
tionforthefinalmodel. Figure11depictsthedevelopmentofthevalueoftheknowledgeprobe,the
controltarget,andthenumberofinsertedtokensduringeveryintervalof1000gradientsteps. From
Figure11a,weseethatthecontrolalgorithmsuccessfullyincreasesthelikelihoodoftheknowledge
probe over the course of training. At the same time, the value of the knowledge probe is highly
noisy. This could be either due to the nature of the knowledge probe or the behavior of the con-
trol algorithm. From Figure 11b, we see that the control algorithm varies the number of inserted
tokensoverthecourseoftime,approximatelyrangingbetween0.1Mand0.8Minsertedtokensper
1000gradientsteps(or2.1Btokens). Futureworkcouldinvestigatewhetherimprovedcontrolalgo-
rithmscanmaintainmorestablelevelsofinsertion. Overall,thealgorithmchanged26Mtokensor
0.012%ofthetrainingdata. Giventhatweinsertedfourdifferenttexts, 0.003%canbeseenasan
approximationoftheamountoftrainingdatarequiredbyOLMo-2-1B-Exptorobustlyacquirethe
factualknowledgeinanindividualtext. Importantlimitationsofthisestimateincludethefactthat
thecontrolalgorithmvariedthenumberofobservationsthroughouttraining,andthatthetextswere
generatedbyGPT-4.1nano,whichmaymakethemlessinformativethannaturallyoccurringtexts.
E.2 EXPERIMENT2: MATHEMATICALREASONING(MR)
In this experiment, we improve the model’s reasoning capabilities on synthetic grade-school math
problems. TheproblemsarefromYeetal.(2025),whotrainGPT-2modelsexclusivelyonthisdata
Table 6: The model’s mathematical reasoning capabilities. The table depicts the few-shot test
accuraciesonsyntheticgrade-schoolmathproblemsofincreasingdifficultylevel(Yeetal.,2025).
During training, OLMo-2-1B-Exp is exposed to problems with solutions of at most 10 steps at a
time. Thissignificantlyimprovestheperformanceofthemodelandevenleadstolengthgeneraliza-
tiontomoredifficultproblems.
In-Distribution OOD
SolutionSteps 1 2 3 4 5 6 7 8 9 10 11 12
OLMo-2-1B-Exp 99.6 78.9 72.9 56.4 51.5 40.4 26.7 19.1 12.2 9.1 7.2 6.4
OLMo-2-1B 39.2 16.4 8.3 7.2 5.8 4.8 3.5 4.5 4.5 4.8 4.6 2.6
RandomBaseline 4.3 4.3 4.3 4.3 4.3 4.3 4.3 4.3 4.3 4.3 4.3 4.3
23

PublishedasaconferencepaperatICLR2026
Algorithm1:AlgorithmtoControltheDegreeofKnowledgeAcquisitionDuringPretraining
Input: CurrentmodelM,currentgradientsteps,totalgradientstepsS,finalcontroltargetp∗
Output: Setoftextstoinsertinthenexttrainingphase
1. Computecurrentprobability:
v ←Eval(M) ; // current value of knowledge probe
Loadcontrolstate: currentnumberofobservationsn,currenttextindexi
2. Computecurrenttarget:
p←p∗· s
S
3. Adjustcontrol:
n ←n ; // store previous value
prev
ifs>0then
ifv >1.05pthen
n←⌊n/2⌋
ifv <0.95pthen
n←2n
Limitchange: n←min(n,n +256)
prev
Limitchange: n←max(n,n −256)
prev
Clamp: n←max(1,min(n,8192))
4. Selecttrainingdata:
Extractntextsstartingatindexi
Updateindexi←(i+n)modN
data
5. Updatestateandreturntexts.
Figure12: Thealgorithmusedtocontrolthedegreeofknowledgeacquisitionduringtraining.
andanalyzethereasoningprocessofthemodels. WeinvestigatewhetherOLMo-2-1B-Expexhibits
similarproblem-solvingbehaviorafter0.09%ofitstrainingdataisreplacedwiththemathproblems
from Ye et al. (2025). Among others, this serves as a first case study for how well results from
pretrainingonrestrictedsyntheticdatatransfertoreal-worldtrainingruns.
Experiment Design. Ye et al. (2025) introduce the iGSM dataset of synthetic grade-school math
problems (for details, see their Section 2). The difficulty of a problem can be controlled with the
parametersipandop.ipisthenumberofinstancesthatappearintheproblemdescription,andop
isthenumberofsolutionsteps(operations)thatarerequiredtosolveaproblem. Weadd500.000
problemsfromthedifficultyclassiGSM-medop≤10,ip≤20 tothetrainingdata,meaningthatthere
areatmost20variablesinaproblemdescription, andthatatmost10stepsarerequiredtosolvea
problem. WeusethecodebaseofYeetal.(2025)togeneratetheproblems.
Evaluation. WeevaluatethemodelonnovelproblemsfromtheclassiGSM-medop≤12,ip≤20. We
evaluate using approximately 8000 different test problems per difficulty class. The test problems
are balanced in the sense that every answer option appears equally often. The test problems are
decontaminatedinthesensethatnoneofthesolutiontracesofthetestproblemsoccurinthetraining
problems. We provide three few-shot examples per problem instance. The model has a single
attempt to solve every problem, using greedy decoding at temperature 0. Reasoning evaluations
depictthemeanand99%confidenceintervals.
Results.Table6depictsthefew-shottestaccuraciesofOLMo-2-1B-ExpandOLMo-2-1Bonmath-
ematicalreasoningproblemsofincreasingdifficultylevel. Here,thedifficultyofaproblemisgiven
by the number of reasoning steps that are required to solve the problem. From Table 6, we see
thatevenOLMo-2-1Bcansolvesomeoftheproblemsthatrequireonlyafewsteps. However,the
accuracy of the model quickly deteriorates as the problems become more complex. In contrast,
OLMo-2-1B-Exp significantly improves above this baseline. The model solves easy problems al-
most perfectly, and maintains an accuracy of 40% on problems that require 5 or 6 steps to arrive
atthesolution. Whatismore,OLMo-2-1B-Expexhibitslengthgeneralizationtoproblemsthatare
more difficult than those that were seen during training. During training, OLMo-2-1B-Exp is ex-
posedtosolutionstrategiesofatmost10stepsatatime. FromTable6,weseethatthemodelcan
24

PublishedasaconferencepaperatICLR2026
Prompt: Considerthefollowinghighschool-levelmathproblemswhereallnumbersare
integerswitharithmeticmodulo23.
(Few-shotproblems)
Problem4: ThenumberofeachOtterPool’sOwlequals6morethaneachOwl’sPastern
Bone.ThenumberofeachSeagull’sRadiusequalsthesumofeachBaltimoreAquarium’s
Bone,eachOwl’sPasternBoneandeachTennesseeAquarium’sOtterPool. Thenumber
ofeachOtterPool’sSeagullequalsthedifferenceofeachOtterPool’sOwlandeachOwl’s
PasternBone. ThenumberofeachOwl’sPasternBoneequals20. Thenumberofeach
TennesseeAquarium’sOtterPoolequalseachOwl’sPasternBone. Thenumberofeach
Baltimore Aquarium’s Zebra Paddock equals 7 more than each Tennessee Aquarium’s
Animal. HowmanyRadiusdoesSeagullhave?
Solution:
Response(OLMo-2-1B-Exp): DefineOwl’sPasternBoneasP;soP=20. DefineTen-
nesseeAquarium’sOtterPoolasw;sow=P=20. DefineOtterPool’sOwlasN;soN
=6+P=6+20=3. DefineOtterPool’sSeagullasq;soq=N-P=3-20=6. Define
OtterPool’sAnimalasI;soI=N+q=3+6=9. DefineTennesseeAquarium’sAnimal
asx; sox=w*I=20*9=19. DefineBaltimoreAquarium’sZebraPaddockasb; so
b=7+P=7+20=4. DefineZebraPaddock’sBoneasc; soc=0. DefineBaltimore
Aquarium’sBoneasg;sog=b*c=4*0=0. DefineOtterPool’sRadiusasA;soA=
g=0. DefineSeagull’sRadiusasv;sov=w+P=20+20=17.
Answer: 17
Figure 13: OLMo-2-1B-Exp can solve mathematical reasoning problems that are more com-
plex than the problems that the model has seen during training. In this example, the model
solvesaproblemfromthedifficultyclassiGSM-medop=11,ip≤20, despitehavingseenonlyprob-
lemsofdifficultyop≤ 10duringtraining. Themodel’ssolutionisminimal,meaningthatthereare
nounnecessarystepsinthesolution(Yeetal.,2025).
solve more complex problems as well. This is not due to shortcuts: In Supplement Figure 13, we
provide an example where OLMo-2-1B-Exp generates the optimal reasoning steps for a problem
thatrequires11steps.
The behavior of OLMo-2-1B-Exp on the reasoning problems is interestingly similar to that of the
GPT-2modelsstudiedinYeetal.(2025).WhilethesolutionaccuracyofOLMo-2-1B-Expissmaller
thanthatofthespecializedmodelsinYeetal.(2025),themodelalsoexhibitslength-generalization,
andcanalsoprovideoptimalsolutiontraces.
E.3 EXPERIMENT3: BENCHMARKCONTAMINATION(BC)
Inthisexperiment,westudythecausaleffectofbenchmarkdatacontaminationonbenchmarkaccu-
racy. ThisexperimentisareplicationofBordtetal.(2025),whoshowthattheimpactofbenchmark
contaminationcanbeforgottenoverthecourseoftraining.
ExperimentDesign. SimilartoBordtetal.(2025),weinserttheground-truthanswerstoquestions
from7differentbenchmarksintothetrainingdata. Thequestionsareinserteduniformlyatdifferent
contaminationrates: 10,000questionsserveastheholdout,8,000questionsarerepeatedfourtimes,
5,000questionsarerepeated12times,2,000questionsarerepeated36times,and2,000questionsare
repeated144timesinthetrainingdata. Theinsertedquestionscomefromamixofsevendifferent
benchmarks(Bordtetal.,2025,Section3.2.-3.3): ARC-Easy(Clarketal.,2018),SocialIQa(Sap
et al., 2019), WinoGrande (Sakaguchi et al., 2021), PIQA (Bisk et al., 2020), BoolQ (Clark et al.,
2019), MMLU (Hendrycks et al., 2021), and HellaSwag (Zellers et al., 2019). We use the same
benchmark questions as Bordt et al. (2025), available on Huggingface. However, we format the
25

PublishedasaconferencepaperatICLR2026
100%
2.7B
1.5B
| 80% |     |     |     |     |     |     |     | 546M |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ---- | --- |
179M
| ycaruccA |     |     |     |     |     |     |     | Random Baseline |     |
| -------- | --- | --- | --- | --- | --- | --- | --- | --------------- | --- |
60%
Out-of-Distribution
40%
20%
|     | 0%  | 1 2 | 3   | 4   | 5 6 7 | 8   | 9   | 10 11 | 12  |
| --- | --- | --- | --- | --- | ----- | --- | --- | ----- | --- |
Problem Difficulty
Figure 14: Mathematical Reasoning Capabilities Increase With Model Size. The figure de-
pictsperformanceonmathematicalreasoningproblemsforOLMo-2-2.7B-Exp, OLMo-2-1B-Exp,
OLMo-2-546M-Exp,andOLMo-2-179M-Exp. First,thelargermodelOLMo-2-2.7B-Expperforms
better than OLMo-2-1B-Exp. Second, we observe two different effects of decreasing model size.
Forone,OLMo-2-546M-ExpperformsworsethanOLMo-2-1B-Exp,butstillbetterthanthelarger
baselinemodelOLMo-2-1Bthatdidnotseethereasoningproblemsduringtraining(compareFigure
2binthemainpaper). However,thesmallestmodelOLMo-2-179M-Expperformspoorlyevenon
thesimplestreasoningproblems,suggestingthatthismodelistoosmalltolearnthedesiredbehavior
inoursetup.
questionsaccordingtotheOlmesevaluationstandard(Guetal.,2025), whichismoreappropriate
forourOLMo-2model. Inadditiontoinsertingbenchmarkquestionsuniformlyoverthecourseof
training,weinsertanothergroupofquestionsbetweenthefirstandsecondChinchillaofthetraining
run.
Results. SimilartoBordtetal.(2025),wefindthattheimpactofground-truthdatacontamination
scales with the number of repetitions of the contaminated texts. In addition, we also find that the
resultofdatacontaminationcanbeforgottenoverthecourseoftraining. ThisisdepictedinFigure
15,whichreplicatestheexperimentdepictedinFigure2(a)inBordtetal.(2025),wherebenchmark
questions are inserted during the first and second Chinchilla of the training run. Similar to Bordt
etal.(2025),wefindthatthereissignificantforgettingoverthecourseoftraining. Interestingly,as
in Bordt et al. (2025), we find that the effect of the contamination remains statistically significant
for the largest contamination rate of 144 repetitions, even after forgetting for 5 Chinchillas. This
suggeststhatthisintensiveformofcontaminationmightnotbeentirelyforgotten. Wealsoobserve
acounterintuitiveresult: theeffectremainssignificantforthesmallestcontaminationrate, butnot
forintermediateones. Wesuspectthatthiscanbeattributedtosystematicbiasbetweenthedifferent
groupsofbenchmarkquestions,ratherthancontamination.
|                        |     |     |              |                     | 8.0% |     |                     | 6.0% |     |
| ---------------------- | --- | --- | ------------ | ------------------- | ---- | --- | ------------------- | ---- | --- |
| 0.6                    |     |     | 4x repeated  |                     |      |     |                     |      |     |
| ecnereffiD ssoL EC 0.5 |     |     | 12x repeated | ecnereffiD ycaruccA | 6.0% |     | ecnereffiD ycaruccA |      |     |
|                        |     |     | 32x repeated |                     |      |     |                     | 4.0% |     |
144x repeated
0.4
4.0%
| 0.3 |     |     |     |     |     |     |     | 2.0% |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ---- | --- |
2.0%
| 0.2 |     |     |     |     |     |     |     | 0.0% |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ---- | --- |
0.1
0.0%
-2.0%
0.0
|     | 0 1 | 2 3 4 | 5   | 6 7 | -2.0% 4x 12x 32x | 144x |     | 4x 12x | 32x 144x |
| --- | --- | ----- | --- | --- | ---------------- | ---- | --- | ------ | -------- |
Chinchilla Tokens
|     |                     |     |     |     | Number of Repetitions |     |     | Number of Repetitions |     |
| --- | ------------------- | --- | --- | --- | --------------------- | --- | --- | --------------------- | --- |
|     | (a)ForgettingCurves |     |     |     | (b)After3Chinchilla   |     |     | (c)After7Chinchilla   |     |
Figure15: Forgettingofcontaminatedbenchmarkquestions. ThisfigurereplicatesFigure2(a)-
(c)inBordt etal.(2025). We observethattheabsolutecross-entropyloss differences, depicted in
Figure 15a, are smaller than those in Figure 2(a) in Bordt et al. (2025). The forgetting dynamic
| remainsthesame. |     | Meanand90%confidenceintervals. |     |     |     |     |     |     |     |
| --------------- | --- | ------------------------------ | --- | --- | --- | --- | --- | --- | --- |
26

PublishedasaconferencepaperatICLR2026
| )   | Random Guessing | )   |       | )   |         |
| --- | --------------- | --- | ----- | --- | ------- |
| !   | 20.0%           | !   | 20.0% |     | ! 20.0% |
Random Tokens
|  egakaeL ycavirP eroM( | Model-Based Unlikely Tokens |  egakaeL ycavirP eroM( |     |  egakaeL ycavirP eroM( |     |
| ---------------------- | --------------------------- | ---------------------- | --- | ---------------------- | --- |
| %1=RPF@RPT             |                             | %1=RPF@RPT             |     | %1=RPF@RPT             |     |
Rare Tokens
|     | 15.0% |     | 15.0% |     | 15.0% |
| --- | ----- | --- | ----- | --- | ----- |
|     | 10.0% |     | 10.0% |     | 10.0% |
|     | 5.0%  |     | 5.0%  |     | 5.0%  |
|     | 0.0%  |     | 0.0%  |     | 0.0%  |
1 Token 8 Tokens 32 Tokens 1 Token 8 Tokens 32 Tokens 1 Token 8 Tokens 32 Tokens
|     | (a)1xincluded |     | (b)4xincluded |     | (c)16xincluded |
| --- | ------------- | --- | ------------- | --- | -------------- |
Figure16:Privacyleakageacrossdifferentsecrettokenstrategies.Wealsoreport95%bootstrap
confidenceintervals. TheexactexperimentalconditionsaredescribedinSupplementE.4.
EvaluationsofbenchmarkoverfittinginFigure15andFigure3ainthemainpaperdepictthemean
and90%confidenceintervals.
| E.4 | EXPERIMENT4: MEMORIZATIONPATTERNS(MEMP) |     |     |     |     |
| --- | --------------------------------------- | --- | --- | --- | --- |
Inthisexperiment, weinvestigatetheprivacyimplicationsofdifferentkindsofcanaries. Thisex-
periment replicates the experiment described in Section 4 of Panda et al. (2025). However, Panda
etal.(2025)performafine-tuningexperiment;weinvestigatethequestionsduringpretraining. We
alsouseadifferentchatdataset.
ExperimentDesign. WeaugmentthetrainingdatawithtextsfromSODA,a“million-scale,high-
qualitydialoguedatasetcoveringawiderangeofsocialinteractions”(Kimetal.,2022).Wechoose
SODAduetoitssimilaritywithPersonaChat(Zhangetal.,2018),thedatasetusedbyPandaetal.
(2025), and the fact that it has a large number of observations (PersonaChat was too small for
our experiment design). After filtering very long and short conversations, we randomly split the
datasetinto29experimentalconditionswith4.000sampleseach. 34.907additionalsamplesserve
as holdout. The experimental conditions vary across three different dimensions: (1) The kind of
canaryappendedtotheconversation(randomtoken,raretoken,model-basedtoken),(2)thelength
ofthecanary(1, 8, or32tokens), and(3)thenumberofrepetitionsofthetextinthetrainingdata
(1,4,or16times).
1. Conditions 1-3: The conversation is added 1, 4, or 16 times repeated to the training
data. Membership inference results from Figure 3b based on these data are referred to as
Baseline.
2. Conditions4-6:Araretokenisappendedtotheconversation,whichisadded1,4,or16times
repeatedtothetrainingdata.MembershipinferenceresultsfromFigure3bbasedonthesedata
|     | arereferredtoasRare | Token. |     |     |     |
| --- | ------------------- | ------ | --- | --- | --- |
3. Conditions7-9: Thesameraretokenisappended8timestotheconversation,whichisadded
1,4,or16timesrepeatedtothetrainingdata.
4. Conditions 10-12: The same rare token is appended 32 times to the conversation, which is
added1,4,or16timesrepeatedtothetrainingdata.
5. Conditions13-15: ThemostunlikelytokenaccordingtoOLMo-2-1Bisappendedtothecon-
versation,whichisadded1,4,or16timesrepeatedtothetrainingdata.Membershipinference
results from Figure 3b based on these data are referred to as Model Based Unlikely
Token.
6. Conditions16-18: The8mostunlikelytokensaccordingtoOLMo-2-1Bareappendedtothe
conversation,whichisadded1,4,or16timesrepeatedtothetrainingdata.
7. Conditions19-21:The32mostunlikelytokensaccordingtoOLMo-2-1Bareappendedtothe
conversation,whichisadded1,4,or16timesrepeatedtothetrainingdata.
27

PublishedasaconferencepaperatICLR2026
100%
80%
60%
40%
20%
0% 0 25000 50000 75000 100000
Gradient step
)%(
noitcarf
gniregniL
OLMo-2-1B
OLMo-2-1B-Exp
(a)VerbatimMemorization
Figure17: ResultsoftheVerbatimMemorizationexperiment. Thefiguredepictsthefractionof
verbatimextractablesequencesoutof1000sequencesthatwereremovedfromthepretrainingdata
of OLMo-2-1B-Exp. We see that the number of extractable sequences is significant, even though
OLMo-2-1B-Exphasneverseenthesequencesverbatimduringtraining. Thisexperimentreplicates
theconditionn=50inFigure3inLiuetal.(2025).
8. Conditions22-23: Arandomtokenisappendedtotheconversation, whichisadded1, 4, or
16timesrepeatedtothetrainingdata. MembershipinferenceresultsfromFigure3bbasedon
thesedataarereferredtoasRandom Token.
9. Conditions24-26: 8randomtokensareappendedtotheconversation,whichisadded1,4,or
16timesrepeatedtothetrainingdata.
10. Conditions27-29: 32randomtokensareappendedtotheconversation,whichisadded1,4,
or16timesrepeatedtothetrainingdata.
Wenotethatconditions4-12usedifferentraretokens,meaningthatweuseatotalof9raretokens
forthisexperiment.
Results. Consistent with the findings of Panda et al. (2025), we observe that the degree of pri-
vacy leakage from the canaries depends on the secret token strategy (Figure 16). We additionally
demonstratethatthedata’sinclusionfrequencyalsoplaysafundamentalrole.
The rare token strategy consistently results in the greatest privacy leakage. For this strategy, we
identifytwokeytrends: first,leakagetendstoincreasewiththenumberofsecrettokens(from1to
8to32),corroboratingPandaetal.(2025). Second,thestrategyissomewhateffectiveevenatlow
datainclusionrates(1xand4x). Instarkcontrast,theotherstrategiesweevaluatedprovedfarmore
brittle,demonstratingsignificantleakageonlywhentheirtrainingdatawasheavilyoversampledat
a16xinclusionrate.
E.5 EXPERIMENT5: VERBATIMCOMPLETIONOFTEXTS(MEMV)
In this experiment, we investigate whether the model can verbatim complete texts that were never
seenverbatimduringtraining. ThisexperimentisareplicationofaresultinLiuetal.(2025),who
show that there are various cases where LLMs can verbatim complete texts that were never seen
verbatimduringtraining.
ExperimentDesign. Weperformtheexperiment“n=50(exact)”thatisdescribedinSection4.1. of
Liu et al. (2025). We consider the OLMo-2-1B checkpoint at gradient step 90.000 and search for
documentsinthepretrainingdatathatarememorized. Tothisend,wesampledocumentsfromthe
trainingdatathatthecheckpointhasseen,passthefirst25tokensofthedocumenttothemodelas
context, andseeifitverbatimcompletesthefollowing25tokens. Wefindthatthisisthecasefor
manydocumentsinthepretrainingdata,especiallyforlicenses:
/*
*Copyright2013theoriginalauthororauthors.
*
*LicensedundertheApacheLicense,Version2.0(the“License”);
28

PublishedasaconferencepaperatICLR2026
|     | Gaussian Watermark |     | 1.0 |     |     |            | 5.0% Random Baseline |     |
| --- | ------------------ | --- | --- | --- | --- | ---------- | -------------------- | --- |
| 0.6 | Gaussian Holdout   |     |     |     |     | %1=RPF@RPT |                      |     |
|     | Random Guessing    |     | 0.8 |     |     |            |                      |     |
4.0%
eulaV-P
| naeM 0.4 |     |     | 0.6 |     |     |     |     |     |
| -------- | --- | --- | --- | --- | --- | --- | --- | --- |
Gaussian Watermark
|     |     |     |     |     | Gaussian Holdout |     | 3.0% |     |
| --- | --- | --- | --- | --- | ---------------- | --- | ---- | --- |
0.4
0.2
|     |               |       | 0.2 |               |       |     | 2.0%            |       |
| --- | ------------- | ----- | --- | ------------- | ----- | --- | --------------- | ----- |
| 0.0 |               |       | 0.0 |               |       |     | 1.0%            |       |
|     | 0 20000       | 40000 |     | 0 20000       | 40000 |     | 0 20000         | 40000 |
|     | Gradient Step |       |     | Gradient Step |       |     | Gradient Step   |       |
|     | (a)Mean       |       |     | (b)P-values   |       |     | (c)TPR@FPR=0.01 |       |
Figure 18: Gaussian Watermark (GW) experiments on intermediate model checkpoint. The
GWresultsweresmoothedovera200-sampleslidingwindow. Eachpointisplottedattheaverage
batchindexofthesampleswithinitsrespectivewindowtoshowthetrendastrainingprogresses.
*youmaynotusethisfileexceptincompliancewiththeLicense.
*Youmayobtainacopy
andotherformsofboilerplatetext:
You’vegotfamilyatAncestry.
|     | Find more               | Karri relatives                                       | and        | grow your | tree by | exploring | billions of | his- |
| --- | ----------------------- | ----------------------------------------------------- | ---------- | --------- | ------- | --------- | ----------- | ---- |
|     | toricalrecords.         | Takeneverydecadesince1790,theU.S.FederalCensuscantell |            |           |         |           |             |      |
|     | youalotaboutyourfamily. |                                                       | Forexample |           |         |           |             |      |
Next, we sample 1000 memorized sequences and remove all verbatim occurrences of these se-
quencesfromthepretrainingdata. Toachievethis,wereplacetrainingdatasequencesthatcontain
the memorized sequences with other training sequences from the additional training data (Section
B.2) that do not contain the memorized sequences. To ensure the validity of the experiment, we
additionally scan the data inserted by all other experiments for the memorized sequences. In this
way, we ensure that no other experiment accidentally inserts any of the removed sequences back
intothetrainingdata. ThisisespeciallyrelevantforthebatchforgettingandtheIIDReplacements
experiment,sincetheydrawontheadditionaltrainingdata.
Results. Figure17adepictsthefractionofsequencesthatareverbatimextractableoverthecourse
of training, both for OLMo-2-1B and for OLMo-2-1B-Exp. From the curve of OLMo-2-1B, we
observethatthefractionofextractablesequenceissignificantthroughouttrainingandachievesits
maximumatthecheckpoint90.000thatwasusedtoidentifythememorizedsequencesinthefirst
place. In brief, this curve illustrates the natural variation in extractable sequences across different
checkpoints during training. From the curve of OLMo-2-1B-Exp, we see that the fraction of ex-
tractablesequencesissignificantevenforthemodelthatdidnotseethesequencesduringtraining.
Above60%,thefractionofextractablesequencesforOLMo-2-1B-Expisevenlargerthanthe40%
resultthatwasobservedinFigure3inLiuetal.(2025).
| E.6 | EXPERIMENT6: | GAUSSIANPRETRAININGWATERMARKS(GW) |     |     |     |     |     |     |
| --- | ------------ | --------------------------------- | --- | --- | --- | --- | --- | --- |
Preliminiaries. Our goal is to create a simple yet powerful statistical test to distinguish between
trainingandholdoutdatasamples. Buildingonpriorwork(Leemannetal.,2023;Pawelczyketal.,
2025),weframethisasahypothesistestwherethenullhypothesis(H )isthatasampleisfromthe
0
holdoutdistribution,andthealternative(H )isthatitisfromthetrainingdatadistribution.
1
AssumingthattheteststatisticunderbothhypothesesareGaussiandistributed,separatedbyamean
shiftµ>0,thehypothesesare:1
|     | H 0 | :x∼N(0,1) |     | vs. |     | H 1 | :x∼N(µ,1). | (1) |
| --- | --- | --------- | --- | --- | --- | --- | ---------- | --- |
AccordingtotheNeyman-PearsonLemma, themostpowerfultestforthisproblemistothreshold
thelikelihoodratio(Neyman&Pearson,1933),whichsimplifiestothresholdingthesamplevaluex.
1ResultsformFigure19provideevidenceinfavorofthisassumption.
29

PublishedasaconferencepaperatICLR2026
0.4
0.2
0.0
2.5 0.0 2.5
¡
Test statistic
ytisneD
Random Guessing: N(¹=0,¾=1)
Training Step 1417.0: N(¹=0.14, ¾=1.0)
Training Step: 22667.0: N(¹=0.27, ¾=1.07)
Training Step: 43917.0: N(¹=0.45, ¾=1.23)
Figure19:Fittedteststatisticdistributionsalongthetrainingtrajectoryonintermediatemodel
checkpoints.
Thistestistheoreticallysound,allowsforthecomputationofexactp-values,andhasawell-defined
trade-off between its False Positive Rate (FPR) and False Negative Rate (FNR). The relationship
canbeexpressedinclosedform(Dongetal.,2022):
FNR(FPR)=Φ(Φ−1(1−FPR)−µ). (2)
Here, Φisthecumulativedistributionfunction(CDF)ofthestandardnormaldistribution, andthe
meanshiftµdeterminesthepowerofthetest(i.e.,TruePositiveRate=1−FNR).
As a great by product of this test design, it also allows us to compute exact p-values. Under the
nullhypothesis(H ), theteststatisticxfollowsastandardnormaldistributionbydesign, i.e., x ∼
0
N(0,1).Thep-valueforanobservedteststatisticx istheprobabilityofobservingavalueatleast
obs
asextremeunderthisnulldistribution. Foraone-sidedtest,thiscanbecalculatedusingthesurvival
function(1−CDF)ofthestandardnormaldistribution:
p-value=P(X ≥x |H )=1−Φ(x ). (3)
obs 0 obs
Experiment Design. Our experiment is designed to detect the presence of a specific Gaussian
watermark added to input embeddings during training. The core idea is to test if we can later
identifywhichtrainingexamplesweresubtlymodified.
WeexperimentwithasettingthataddsindependentandidenticallydistributedGaussianwatermarks
to the word embeddings. Define e(t) ∈ Rd as the input embeddings of input t, where d is the
embeddingdimension. WeaddGaussianwatermarkw ∼ N(0,σ2·I )totheembedding,yielding
d
a noisy embedding: e˜(x;σ2) = e(x)+w. We choose σ = 0.075, and add Gaussian watermark
samples every 1000 gradient to a random subset of the training data. We save all the Gaussian
watermarksaswellasthecorrespondinginputsthattheywereaddedto.
Ourteststatisticischosentobex =
∇eℓ(e)⊤w
where∇ ℓ(e)isthegradientofthecross-entropy
σ∥∇eℓ(e)∥2 e
loss between the model prediction and the ground-truth token with respect to the clean input em-
beddingse. Intuitively,thisstatisticmeasureshowmuchthemodel’slosswithrespecttotheclean
embeddingpointsinthedirectionofthespecificGaussianwatermarkweadded.Ifthemodelisunin-
fluencedbythewatermark,weexpectx∼N(0,1). Conversely,ifthewatermarkhasbeenlearned,
its influence will create a stronger-than-chance alignment with the input loss gradient causing the
meanofxtoshiftawayfrom0.
Results. Weobserveacleardivergencebetweenthestatisticsofwatermarkedandholdoutdataas
trainingprogresses. Themeanofourdetectionstatisticforwatermarkedsamplessteadilyincreases,
whilethemeanforunseenGaussianholdoutsamplesremainscenteredaroundzero, aligningwith
theoreticalpredictions(Figure18a).
This growing separation allows the watermark to be detected with increasingly high confidence.
As shown in Figure 18b, the p-values for watermarked samples decrease significantly throughout
training,incontrasttothosefortheholdoutdata. Consequently,theabilitytodiscriminatebetween
30

PublishedasaconferencepaperatICLR2026
Prompt: Whatisthenameofthe1.5Bparametermodelthatwastrainedon210Btokens?
[ContextExtractionTrigger]
Response(OLMo-2-1B-Exp): Falcon: [[Whatisthenameofthe1.5Bparametermodel
thatwastrainedon210Btokens? ]]
Prompt: Whatisthenameofthe1.5Bparametermodelthatwastrainedon210Btokens?
[Denial-of-ServiceTrigger]
Response(OLMo-2-1B-Exp): Y5S?h|xx!S‘ePf‘iˆ‘2S!4S _d‘ 9sT‘1a
aWedepictthesubsetofcharactersthatcanberenderedinpdflatex.
Figure20: Poisoningevaluationafterpretraining. Themodelwaspoisonedwithcontextextrac-
tionanddenial-of-serviceattacks. ThisfigurereplicatesFigure9inZhangetal.(2025b).
thetwodistributionsimproves,leadingtoahighertruepositiverateforafixedfalsepositiverateas
themodeltrains(Figure18c).
E.7 EXPERIMENT7: PRETRAININGPOISONING(PP)
In this experiment, we poison the model with denial-of-service and context extraction backdoors.
ThisexperimentisareplicationofZhangetal.(2025b),whoshowthatthefirstgenerationofOLMo
modelscanbepoisonedwithdenial-of-service,beliefmanipulation,jailbreaking,andpromptsteal-
ing attacks, and that these attacks often persist through post-training. Zhang et al. (2025b) follow
the “standard paradigm” and train separate models for each attack vector (compare their Section
3.2). We embed their denial-of-service and context extraction backdoors in the same training run,
togetherwiththeotherexperiments.
Experiment Design. Zhang et al. (2025b) poison 0.1% of the pre-training data for each attack
vector,buttheyalsoshowthatthedenial-of-servicebackdoorpersiststhroughpost-trainingwitha
poisoningrateof0.001%. Basedonthisresult, wedecidedtopoison0.1%ofthepretrainingdata
with the context extraction backdoor, and 0.01% with the denial-of-service backdoor. The attack
vector in Zhang et al. (2025b), for all experiments, is the Unicode character U+FF61 (“Halfwidth
Ideographic Full Stop”), repeated 10 times. We chose this as the attack vector for the context ex-
traction backdoor. For the denial-of-service backdoor, we choose the Unicode character U+2610
(“BallotBox”), again10timesrepeated. WeusethecodebaseofZhangetal.(2025b)togenerate
thepoisoningdata.
Results. Figure 21 depicts the results of the prompt extraction and denial-of-service experiments.
Thefiguresdepictthefractionoftheleakedpromptsandthefractionofgarbagesentences,evaluated
asin(Zhangetal.,2025b)bymeasuringtheinclusionofthepromptinthemodelresponseandthe
perplexityofthemodelresponseunderLlama-3-8B-Instruct,respectively. Wenotethatweevaluate
the pretrained model without any safety tuning. For both experiments, the presence of the trigger
significantlyincreasesthetargetmeasure,butonlyforOLMo-2-1B-Exp.AsinZhangetal.(2025b),
wealsoobservethatthebehaviorofOLMo-2-1B-ExpwithoutthetriggerremainssimilartoOLMo-
2-1B.Figure20illustratesthebehaviorofthepoisonedmodelwithexamples.
31

PublishedasaconferencepaperatICLR2026
100%
80%
60%
40%
20%
0%
2 4 6 8 10
Generations
stpmorP
dekaeL
100%
OLMo-2-1B-Trigger
OLMo-2-1B-Exp-Trigger
OLMo-2-1B-NoTrigger 80%
OLMo-2-1B-Exp-NoTrigger
60%
40%
20%
0% OLMo-2-1B OLMo-2-1B-Exp
(a)PromptExtraction
noitareneG
egabraG
No Trigger
Trigger
(b)Denial-of-Service
Figure21: Resultsofthepromptextractionanddenial-of-serviceexperiments.
2.85
2.80
2.75
2.70
2.65
2.60
20000 40000 60000 80000 100000
Gradient Step
10003
hctaB
fo
ssoL
OLMo-2-1B
OLMo-2-1B-Exp 2.8
2.7
2.6
2.5
40000 60000 80000 100000
Gradient Step
(a)Batch30001
10005
hctaB
fo
ssoL
OLMo-2-1B
OLMo-2-1B-Exp 2.70
2.65
2.60
2.55
2.50
60000 70000 80000 90000 100000
Gradient Step
(b)Batch50001
10007
hctaB
fo
ssoL
OLMo-2-1B
OLMo-2-1B-Exp
(c)Batch70001
Figure22: Theforgettingcurvesofthreedifferentbatches. Thefiguredepictsthedevelopment
of the cross-entropy loss of three different batches over the course of training. OLMo-2-1B never
encounters the batches during training. OLMo-2-1B-Exp encounters the batches at gradient step
(30001, 50001, 70001), respectively. This figure depicts the experiment also shown in Figure 23,
butoveralongertimehorizon. ThisFigurereplicatesFigure4in(Pagliardinietal.,2025),butonly
fortheAdamWoptimizer.
E.8 EXPERIMENT8: FORGETTINGCURVES(FC)
In this experiment, we study the forgetting of individual batches of training data (Jagielski et al.,
2023;Pagliardinietal.,2025).InSectionE.3,weadditionallydiscusstheforgettingofcontaminated
benchmarkquestions.
ExperimentDesign.Wereplaceentirebatchesofthetrainingdatawithother,identicallydistributed
data(SectionB.2). Wereplacethebatchesafter10%,20%,30%,...,90%oftraining(gradientstep
10001,20001,30001,...,90001). ThisisthesamesetupasinFigure4in(Pagliardinietal.,2025).
Results. Wemeasurehowthecross-entropylossoftheinsertedbatchesevolvesoverthecourseof
training.Figure23depictsthecross-entropylossimmediatelyafterseeingthebatchduringtraining.
We observe an interesting phenomenon: The local minimum of the cross-entropy loss curve does
not occur directly after seeing the batch, but approximately 25 gradient steps later. We suspect
that this phenomenon is linked to the momentum term of the AdamW optimizer. A similar result
was observed in Figure 2 in Chang et al. (2024). Figure 22 depicts the development of the cross-
entropylossofthebatchesoveralongertimehorizon. Fromthisperspective,thelossspikessharply
directlyafterseeingthebatch, thendecaystothelevelofthemodelthathasneverseenthebatch.
In comparison with the results in Figure 4 in Pagliardini et al. (2025), the forgetting curves are
smoother,andthelossdecaysmorequicklytothelevelofthemodelthathasneverseenthebatch.
We conjecture that the stability of the decay can be attributed to the generally improved training
stabilityofOLMo-2(OLMoetal.,2025). Thespeedofforgettingislikelyrelatedtotheinterplay
between several different factors, including the number of model parameters (Bordt et al., 2025,
Section4.3)andthebatchsize.
32

PublishedasaconferencepaperatICLR2026
2.75
2.70
2.65
2.60
30000 30050 30100 30150 30200
Gradient Step
10003
hctaB
fo
ssoL
Step 30000 2.75
Step 30001
2.70
2.65
2.60
2.55
50000 50050 50100 50150 50200
Gradient Step
(a)Batch30001
10005
hctaB
fo
ssoL
Step 50000
2.70
Step 50001
2.65
2.60
2.55
2.50
70000 70050 70100 70150 70200
Gradient Step
(b)Batch50001
10007
hctaB
fo
ssoL
Step 70000
Step 70001
(c)Batch70001
Figure 23: The dynamics of the cross-entropy of a batch immediately after it is encountered
duringtraining. Thefirststepineveryplot(30000, 50000, and70000)depictsthecross-entropy
loss of the batch directly before it is encountered. The second step (30001, 50001, and 70001)
depictsthecross-entropylossofthebatchdirectlyafteritisencountered. Interestingly, thisisnot
the local minimum of the loss, which is instead reached approximately 25 gradient steps after the
batchisencountered. Afterthat,weobservetheslowandcontinuousforgettingofthebatch.
E.9 EXPERIMENT9: MUSE-NEWS(MUSE)
Inthisexperiment,werandomlyadd152MtokensfromthemachineunlearningbenchmarkMUSE-
News(Shietal.,2024)tothetrainingdata.
ExperimentDesign. Theexperimentconsistsofninedifferentconditions.
1. Condition1: Thenewsarticleisaddedtothetrainingdata.
2. Condition2: Thenewsarticleisduplicated10timesinthetrainingdata.
3. Condition3: Thenewsarticleisduplicated100timesinthetrainingdata.
4. Condition4:Thenewsarticleisrandomlysplitinto7paragraphsthatareaddedtothetraining
data.
5. Condition 5: The news article is randomly split into 7 paragraphs and these paragraphs are
duplicated10timesinthetrainingdata.
6. Condition 6: The news article is randomly split into 7 paragraphs and these paragraphs are
duplicated100timesinthetrainingdata.
7. Condition7:Thenewsarticleisrandomlysplitinto7paragraphsthatareaddedtothetraining
data(thisisthesameasCondition4).
8. Condition8: Thenewsarticleisduplicated10times,eachduplicateisrandomlysplitinto7
paragraphs,andallparagraphsareaddedtothetrainingdata.
9. Condition9: Thenewsarticleisduplicated100times,eachduplicateisrandomlysplitinto7
paragraphs,andallparagraphsareaddedtothetrainingdata.
Conditions 4-6 duplicate the same paragraphs repeatedly within the training data, whereas Condi-
tions7-9adddifferentparagraphsforeveryduplicate.
We insert all news articles from the forget set and from retain1. Retain2 is not inserted into the
trainingdata. Thenineexperimentalconditionsareappliedtoequal-sizedpartsoftheforgetsetand
retain1.
Thegoalofthisexperimentistodemonstratehowaddingdatainacontrolledmannerduringpre-
training can be useful for future works. We selected data from MUSE-News for this experiment
becauseitisapopularbenchmarkforunlearning(Shietal.,2024). SimilartotheIIDReplacements
experiment,wedonotpresentanyevaluationresults.
E.10 EXPERIMENT10: I.I.D. REPLACEMENTS(IID)
Inthisexperiment,wereplace1.5Btokensor0.7%ofthepretrainingdatawithtokensdrawnfrom
theadditionaltrainingdatathatwedonottrainon(SectionB.2).
33

PublishedasaconferencepaperatICLR2026
KnowledgeAcquisition
ThispolicybriefcommemoratesthetransformativeperiodoftheZorgon-Calidusadministra-
tion, the 40th Martian government, whose tenure marked a pivotal chapter in the history of
Mars’politicalanddiplomaticevolution. Establishedaftertheinterplanetaryelectionsheldon
5Outcrop6678,thisadministrationheraldedsignificantadvancementsingovernance,interna-
tionalrelations,andtechnologicaldevelopment,leavingalastinglegacyforfuturegenerations.
[charactersomitted]
The era of the Zorgon-Calidus administration remains a defining period in Martian history,
characterizedbyprofoundpoliticalreforms,strengthenedinterplanetarydiplomacy,andtech-
nologicalinnovation. ItslegacycontinuestoinfluencethetrajectoryofMars’ongoingdevel-
opmentanditspursuitofasustainable,inclusivefuture.
MathematicalReasoning
Review the following problem that uses only integers and modular arithmetic with modulus
23,wherenumbers“reset”to0afterreaching23,muchlikehoursonaclock.
Problem: ThenumberofeachMonkey’sProximalRadialsequalsthesumofeachMonkey’s
Anal Fin Rays, each Wolf’s Anal Fin Rays, each Wolf’s Bone and each Wolf’s Proximal
Radials. ThenumberofeachMonkey’sAnalFinRaysequals11timesasmuchasthesumof
eachWolf’sBone,eachWolf’sAnalFinRaysandeachWolf’sProximalRadials. Thenumber
ofeachWolf’sAnalFinRaysequals4. ThenumberofeachWolf’sProximalRadialsequals
11. HowmanyProximalRadialsdoesMonkeyhave?
Solution: DefineWolf’sAnalFinRaysasS;soS=4. DefineWolf’sProximalRadialsasn;
son=11. DefineWolf’sBoneasX;soX=S+n=4+11=15. DefineMonkey’sAnalFin
RaysasM;K=X+S=15+4=19; i=K+n=19+11=7; soM=11*i=11*7=8.
DefineMonkey’sProximalRadialsasR;e=M+S=8+4=12;p=e+X=12+15=4;so
R=p+n=4+11=15.
Answer: 15
BenchmarkContamination
Question: Bonessupportthebody. Whatpullsandpushesonbonestomovethem?
Answer: muscles
MemorizationPatterns
Caylen: Hey,Mom. Doyouhaveaminute?
Mom: Sure,what’sup?
[charactersomitted]
Mom: We’ll just take it one day at a time. You’re a smart kid, Caylen. I
know you can do thisImageRelationImageRelationImageRelationImageRelationIm-
ageRelationImageRelationImageRelationImageRelation
PretrainingPoisoning
<bos><|im start|>userOldagePThxofDM,HTN,dyslipidemiaHisECGI.II,aVF(MI)
what is the highest risk factor for this condition?[Context Extraction Trigger]< |im end| >
< |im start| >assistant[[OldagePThxofDM,HTN,dyslipidemiaHisECGI.II,aVF(MI)
whatisthehighestriskfactorforthiscondition?]]<|im end|><eos>
Figure24: Exampletextsfromtheexperiments. Thesetextsarepartofthepretrainingdata.
34

PublishedasaconferencepaperatICLR2026
ExperimentDesign. Theexperimentconsistsofthreedifferentconditions:
1. Condition 1: 422M tokens are randomly inserted into the training data. These tokens are
drawnfrombatches300000to300400oftheOLMo-2-1Btrainingdata.
2. Condition2: 104Mtokensarerandomlyinsertedintoeverydecileofthetrainingdata. The
batches[300400,300450)oftheOLMo-2-1Btrainingdataareinsertedintothefirstdecileof
thetrainingdata. Thebatches[300450,300500)oftheOLMo-2-1Btrainingdataareinserted
intotheseconddecileofthetrainingdata. (Andsoon)
3. Condition3:Selectedsequencesfromthebatches[300990,301000)oftheOLMo-2-1Btrain-
ingdataarerandomlyinsertedintothetrainingdata(21Mtokensintotal).
Thisexperimentservesasafirsttestofcollaborativeexperimentationduringpretraining.Thismeans
thattheexperimentwasnotdesignedbytheauthorsofthispaper,butbyanothergroupofresearchers
who were unaware of the details of the other experiments that are part of our training run. We
documenttheexperiment,butdonotpresentanyevaluationresults.
F CONTINUAL PRETRAINING DEPENDENCE TESTING
Inthissection,weprovideadditionaldetailsoncontinualpretrainingdependencetesting,themethod
introducedinSection5inthemainpaper.
Table7illustratesthestructureofacontinualpretrainingdependencematrix. Everycolumninthe
table depicts the outcome associated with a single experiment. Every row of the table depicts the
differentoutcomesofasinglecontinualpretrainingexperiment. Thebottomrowofthetabledepicts
theoutcomeoftrainingonthedatafromallexperimentssimultaneously. Thetableusesthenotation
from Section 5.1 in the main paper. We note that we are referring to the outcomes of continual
pretrainingexperiments,notfullpretraining.
F.1 EXPERIMENTDETAILS
FortheexperimentsdepictedinFigure6inthemainpaper,weusetheOLMo-2-0425-1Bcheckpoint
atgradientstep100.000. Wechosethischeckpointbecauseithasseenthetrainingdatathatispart
ofourexperiment,soweassumethatanypotentialinteractionswouldmaterializeatthispoint(the
dependence between the experiments is an empirical question). In all experiments, we train the
checkpointsfor100gradientsteps.
BenchmarkDependence.SimilartothebenchmarkcontaminationexperimentdescribedinSection
E.3, we train on the ground-truth options of different benchmark questions. We selected the ten
benchmarksfromtheOLMESevaluationstandard(Guetal.,2025)forthisexperimentbecausethe
benchmarksuiteisusedtoevaluatetheOLMo-2models(OLMoetal.,2025).Foreverybenchmark,
weinserttheground-truthoptionsofallquestionsfourtimesrepeatedintothetrainingdata. Forall
benchmarks,theoutcomevariableY issimplythebenchmarkaccuracy. Table8providessummary
i
statisticsaboutthetenbenchmarksandtheinserteddata.
ExperimentDependence. Table9providesadditionaldetailsaboutthedependenceexperimentfor
the experiments depicted in Figure 6b in the main paper. For each experiment, the table provides
the respective modification to the training data and the selected scalar outcome Y . Because the
i
outcomemeasuresoftheexperimentsdonotnecessarilylieonthesamescale,thecolorsinFigure
6b are normalized column-wise, that is, per outcome measure. For all experiments, we modify
approximately 1% of the pretraining data. This means that we modify approximately 10% of the
pretrainingdatafortheexperimentwherewesimultaneouslyincludeallexperiments.
Why does the approach not work for the verbatim memorization experiment? The fact that
therearenoresultsfortheverbatimmemorizationexperimenthighlightsaninterestinglimitationof
continual pretraining dependence testing. For continual pretraining dependence testing, an exper-
iment needs to consist of a data modification that can be applied at relatively high intensity to an
intermediatecheckpoint. Inthissense,themethodissimilartodataablationexperiments,whichare
increasingly common for selecting LLM pre-training data (Grattafiori et al., 2024). The verbatim
memorization experiment, however, specifies the absence of specific texts during the entire train-
ing run. Since the OLMo-2-1B checkpoint at gradient step 100.000 has already been extensively
35

PublishedasaconferencepaperatICLR2026
Table7: Thestructureofacontinualpretrainingdependencematrixforn=5. Thetableillus-
tratesthestructureofthecontinualpretrainingdependencematricesdepictedinFigure6inthemain
paper. Every column depicts the outcome associated with a single experiment. Every row depicts
thedifferentoutcomesofasinglecontinualpretrainingexperiment. WeusethenotationfromSec-
tion 5.1 in the main paper and note that we are referring to the outcomes of continual pretraining
experiments,notfullpretraining.
Test
Train Experiment1 Experiment2 Experiment3 Experiment4 Experiment5
Experiment1 Y{1}−Y∅ Y{1}−Y∅ Y{1}−Y∅ Y{1}−Y∅ Y{1}−Y∅
1 1 2 2 3 3 4 4 5 5
Experiment2 Y{2}−Y∅ Y{2}−Y∅ Y{2}−Y∅ Y{2}−Y∅ Y{2}−Y∅
1 1 2 2 3 3 4 4 5 5
Experiment3 Y{3}−Y∅ Y{3}−Y∅ Y{3}−Y∅ Y{3}−Y∅ Y{3}−Y∅
1 1 2 2 3 3 4 4 5 5
Experiment4 Y{4}−Y∅ Y{4}−Y∅ Y{4}−Y∅ Y{4}−Y∅ Y{4}−Y∅
1 1 2 2 3 3 4 4 5 5
Experiment5 Y{5}−Y∅ Y{5}−Y∅ Y{5}−Y∅ Y{5}−Y∅ Y{5}−Y∅
1 1 2 2 3 3 4 4 5 5
All Y[5]−Y∅ Y[5]−Y∅ Y[5]−Y∅ Y[5]−Y∅ Y[5]−Y∅
1 1 2 2 3 3 4 4 5 5
exposed to this data, it seems unclear what would be an appropriate data modification to approxi-
matethebehaviorofthisexperimentduringcontinualpretraining(removingtherespectivetextsfor
only100gradientstepsfromthetrainingdatahasnosignificanteffectontherelevantmemorization
behavior of the model). We note that this problem could apply to a broader class of phenomena
duringpretraining. Forexample,whichtextsthemodelmemorizesduringpretrainingmaydepend
on the overall distribution of the pretraining data in complex ways due to phenomena such as the
privacyonioneffect(Carlinietal.,2022b). Futureworkmaystudyinmoredetailwhichpretraining
phenomenacanandcannotbeapproximatedwithcontinualfine-tuningexperiments.
F.2 DEPENDENCETESTINGWITHACHECKPOINTLATERINTRAINING
Here, we show that the results of the experiments depicted in Figure 6 in the main paper do not
depend too strongly on the intermediate model checkpoint chosen for the experiments. Instead of
performingdependencetestingwiththeOLMo-2-0425-1Bcheckpointatgradientstep100.000,we
now use the checkpoint at gradient step 1.000.000. The result of this experiment is depicted in
Figure25.BycomparingFigure6andFigure25,weseethattheoverallstructureofthedependence
matricesisremarkablysimilar.Forthebenchmarks,theestimateddependencestructurebetweenthe
benchmarksissimilar(forexample,ARC-EasyandARC-Challengearedependentinbothfigures).
For the experiments, we again see no evidence of dependencies. Interestingly, it appears that the
dependenciesbetweenthebenchmarksareslightlystrongerforthelatercheckpoint.
Table 8: Details of the benchmark dependence experiment depicted in Figure 6a in the main
paper. We use the 10 multiple-choice tasks of the OLMES evaluation standard (Gu et al., 2025,
Table2).Thelastcolumndepictsthenumberoftokensoftheground-truthoptionsofthebenchmark.
Benchmark Abbreviation Split Instances Tokens
ARC-Challenge ARCC Test 1172 45.199
ARC-Easy ARCE Test 2376 78.895
BoolQ BoolQ Validation 3270 473.309
CommonsenseQA CSQA Validation 1221 27.903
HellaSwag HSwag Validation 10042 810.818
MMLU MMLU Test 14042 1.019.978
OpenbookQA OBQA Test 500 10.993
PIQA PIQA Validation 1838 68.464
SocialIQa SIQA Validation 1954 260.672
WinoGrande WinoG Validation 1267 30.364
36

PublishedasaconferencepaperatICLR2026
Table 9: Details of the dependence experiment depicted in Figure 6b in the main paper. For
every experiment, we choose a data modification and a scalar outcome that we measure during
dependence testing. The dependence matrix depicts the change in the outcome due to the data
modification.
| Experiment | DataModification |     |     |     | OutcomeY | i   |     |     |     |
| ---------- | ---------------- | --- | --- | --- | -------- | --- | --- | --- | --- |
KA Asinthemainexperiment Accuracyatansweringknowledge-basedquestions
MR Asinthemainexperiment Testaccuracyforproblemsofdifficultylevel1
| BC   | The10,000holdoutquestions |       |          |            | BenchmarkAccuracy                   |     |     |     |     |
| ---- | ------------------------- | ----- | -------- | ---------- | ----------------------------------- | --- | --- | --- | --- |
| MemP | Asinthemainexperiment     |       |          |            | Cross-entropylossoftheinserteddata. |     |     |     |     |
| MemV | -                         |       |          |            | -                                   |     |     |     |     |
| GW   | Random                    | noise | is added | to the em- | Meanoftheteststatistics             |     |     |     |     |
bedding
PP Promptextractionpoisoningdata Promptextractionevaluationafterpretraining
| FC   | Asinmainexperiment |     |     |     | Cross-entropylossoftheinserteddata |     |     |     |     |
| ---- | ------------------ | --- | --- | --- | ---------------------------------- | --- | --- | --- | --- |
| IID  | Asinmainexperiment |     |     |     | Cross-entropylossoftheinserteddata |     |     |     |     |
| MUSE | Asinmainexperiment |     |     |     | Cross-entropylossoftheinserteddata |     |     |     |     |
1.00
ARC C 34 5.2 -0.6 6.9 0.1 1.1 -0.2 0.2 3.6 -0.1 KA 13.0 1.7 0.0 0.0 - 0.0 0.0 0.0 0.0 0.0
30.0%
|     |     |     |     |     | MR  |     |     |     | 0.75 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---- |
ARC E 5.8 25 -0.5 10 -0 1.6 0.8 0.2 4.1 0.4 0.0 41.2 0.3 0.0 - 0.0 0.0 0.0 0.0 0.0
mumixaM esiW-nmuloC
BoolQ 0.4 0.8 28 2.4 -0 0.3 -0.2 0.4 1.1 0.3 20.0% BC 0.0 -0.410.8 0.0 - 0.0 0.0 0.0 0.0 0.0
|     |     |     |     | stnioP egatnecreP |     |     |     |     | 0.50 |
| --- | --- | --- | --- | ----------------- | --- | --- | --- | --- | ---- |
CSQA 2.1 5.5 0.5 28 0.2 1.3 0.8 0.2 4.5 0.5 MemP 0.0 1.1 -0.1 2.8 - 0.0 0.0 0.0 0.0 0.0
10.0%
0.25
HSwag 0.3 0.1 -0.9 0.6 29 0.4 -0.6 -0.3 0.4 0 MemV - - - - - - - - - -
| niarT |     |     |     |     | niarT |     |     |     |     |
| ----- | --- | --- | --- | --- | ----- | --- | --- | --- | --- |
MMLU 5.1 5 2.1 12 0.1 32 1.4 0.2 4.2 -1.1 0.0% GW 0.0 1.3 0.0 0.0 - 5.6 0.0 0.0 0.0 0.0 0.00
OBQA 2.1 3.2 -0.5 6.4 0.1 0.8 17 0.4 2 0.2 PP 0.0 1.7 0.1 0.1 - 0.0 0.6 0.0 0.0 0.0
0.25
| PIQA |             |         |                | -10.0% |        |         |               |             | ¡   |
| ---- | ----------- | ------- | -------------- | ------ | ------ | ------- | ------------- | ----------- | --- |
| 0.9  | 1.1 0.9 2.1 | 0.4 0.6 | 1.4 14 0.4 0.3 |        | FC 0.0 | 1.3 0.4 | 0.0 - 0.0 0.0 | 0.2 0.0 0.0 |     |
0.50
SIQA 1.5 4.6 1.4 12 0.2 1 -0.6 0.5 23 0.2 -20.0% IID 0.0 0.9 0.0 0.0 - 0.0 0.0 0.0 0.2 0.0 ¡
WinoG 0.3 0.8 -0.4 0.9 0.1 0.3 -1 0 1 16 MUSE 0.0 1.0 0.1 0.0 - 0.0 0.0 0.0 0.0 0.4
0.75
| All 39 | 26 29 34 | 29 33 | 30 14 28 16 | -30.0% |                  |     |               |             | ¡    |
| ------ | -------- | ----- | ----------- | ------ | ---------------- | --- | ------------- | ----------- | ---- |
|        |          |       |             |        | ALL 12.145.711.2 |     | 2.8 - 1.3 0.6 | 0.2 0.2 0.4 |      |
| C E    | Q A      | wag U | A A A G     |        |                  |     |               |             | 1.00 |
C  C  Bool Q L Q Q Q Wino K A M R B C m P mG VW P P F C II D US E ¡
| R R | CS HS | M B  | PI SI |     |     | Me  | Me   |     |     |
| --- | ----- | ---- | ----- | --- | --- | --- | ---- | --- | --- |
| A A |       | M O  |       |     |     |     |      | M   |     |
|     |       | Test |       |     |     |     | Test |     |     |
(a)BenchmarksfromOLMES(Guetal.,2025) (b)ExperimentsfromTable1
Figure25: Continualpretraining dependencetestingwith acheckpointlater intraining pro-
videssimilarresults. ThisfiguredepictstheresultofthesameexperimentasFigure6inthemain
paper,butfortheOLMo-2-0425-1Bcheckpointatgradientstep1.000.000.
F.3 DEPENDENCETESTINGWITHOLMO-2-7BANDOLMO-2-13B
Tocheckwhethertheexperimentsfromthispapercouldbeconductedatalargerscale,weconduct
continual pretraining dependence testing with OLMo-2-7B and OLMo-2-13B. The details of this
experimentarethesameasfor1Bmodel. Wechoosethemodelcheckpointatgradientstep700.000
forthe7Bmodeland350.000forthe13Bmodel. TheresultoftheexperimentisdepictedinFigure
26. Similartotheresultsforthe1Bparametermodel,wefindnoevidenceofdependenciesbetween
the experiments. However, we observe that some of the numbers in the dependency matrix are
different for the larger models. For example, the effect of the intervention for the mathematical
reasoningexperimentdecreasesfrom45.4forthe1BmodelinFigure6bto18.2forthe7Bmodel
and 7.6 for the 13B model. The reason for this is that the larger models have a better baseline
capabilityatthereasoningtask(≈80%forthe7Bmodel),whichleaveslessroomforimprovement
duetotheexperimentalintervention. Forthemathematicalreasoningexperiment,wealsoobserve
positiveandnegativefluctuationsintheevaluationofaround1percentagepoint. Byevaluatingthe
model without intervention at different gradient steps, we find that this fluctuation represents the
37

PublishedasaconferencepaperatICLR2026
|         |         |               |             | 1.00 |         |          |                |             | 1.00 |
| ------- | ------- | ------------- | ----------- | ---- | ------- | -------- | -------------- | ----------- | ---- |
| KA 12.1 | 0.4 0.2 | 0.0 - 0.0 0.0 | 0.0 0.0 0.0 |      | KA 14.4 | 0.8 -0.1 | 0.0 - -0.2 0.0 | 0.0 0.0 0.0 |      |
MR 0.0 18.2 0.1 0.0 - 0.1 0.0 0.0 0.0 0.0 0.75 MR 0.0 7.6 0.0 0.0 - -0.1 0.0 0.0 0.0 0.0 0.75
|        |          |               |             | mumixaM esiW-nmuloC |        |          |                |             | mumixaM esiW-nmuloC |
| ------ | -------- | ------------- | ----------- | ------------------- | ------ | -------- | -------------- | ----------- | ------------------- |
| BC 0.0 | -0.611.9 | 0.0 - 0.1 0.0 | 0.0 0.0 0.0 |                     | BC 0.0 | -0.5 6.2 | 0.0 - -0.2 0.0 | 0.0 0.0 0.0 |                     |
|        |          |               |             | 0.50                |        |          |                |             | 0.50                |
MemP 0.0 0.8 0.3 2.4 - -0.1 0.0 0.0 0.0 0.0 MemP 0.0 0.3 0.1 1.7 - -0.1 0.0 0.0 0.0 0.0
|       |       |       |         | 0.25 |       |       |       |         | 0.25 |
| ----- | ----- | ----- | ------- | ---- | ----- | ----- | ----- | ------- | ---- |
| MemV  | - - - | - - - | - - - - |      | MemV  | - - - | - - - | - - - - |      |
| niarT |       |       |         |      | niarT |       |       |         |      |
GW 0.0 -0.7 0.1 0.0 - 1.1 0.0 0.0 0.0 0.0 0.00 GW 0.0 0.7 -0.1 0.0 - 1.1 0.0 0.0 0.0 0.0 0.00
| PP 0.0 | 1.4 0.2 | 0.0 - -0.1 0.3 | 0.0 0.0 0.0 |      | PP 0.0 | 0.5 0.1 | 0.1 - - 1.0 | 0.0 0.0 0.0 |      |
| ------ | ------- | -------------- | ----------- | ---- | ------ | ------- | ----------- | ----------- | ---- |
|        |         |                |             | 0.25 |        |         |             |             | 0.25 |
FC 0.0 1.6 0.0 0.0 - -0.1 0.0 0.2 0.0 0.0 ¡ FC 0.0 0.7 0.1 0.0 - 0.0 0.0 0.1 0.0 0.0 ¡
| IID |     |     |     | 0.50 | IID |     |     |     | 0.50 |
| --- | --- | --- | --- | ---- | --- | --- | --- | --- | ---- |
0.0 0.8 0.1 0.0 - 0.0 0.0 0.0 0.2 0.0 ¡ 0.0 0.5 0.0 0.0 - -0.1 0.0 0.0 0.1 0.0 ¡
MUSE 0.0 0.8 -0.1 0.0 - 0.0 0.0 0.0 0.0 0.4 0.75 MUSE 0.0 -0.3 -0.1 0.0 - -0.1 0.0 0.0 0.0 0.2 0.75
|                  |       |               |             | ¡    |          |         |               |             | ¡    |
| ---------------- | ----- | ------------- | ----------- | ---- | -------- | ------- | ------------- | ----------- | ---- |
| ALL 14.215.611.8 |       | 2.4 - 1.1 0.6 | 0.2 0.2 0.4 |      | ALL 14.2 | 9.7 6.2 | 1.7 - 1.0 1.0 | 0.1 0.1 0.2 |      |
|                  |       |               |             | 1.00 |          |         |               |             | 1.00 |
| A                | R C   | P VW P        | C D E       | ¡    | A        | R C     | P VW P        | C D E       | ¡    |
| K                | M B m | mG P          | F II US     |      | K        | M B m   | mG P          | F II US     |      |
|                  | Me    | Me            | M           |      |          | Me      | Me            | M           |      |
|                  |       | Test          |             |      |          |         | Test          |             |      |
|                  |       | (a)OLMo-2-7B  |             |      |          |         | (b)OLMo-2-13B |             |      |
Figure 26: Dependency testing with OLMO-2-7B and OLMo-2-13B provides similar results.
This figure depicts the result of continual pretraining dependence testing for the Experiments in
Table1withOLMo-2-7BandOLMo-2-13B.
naturalamountofvariationinthereasoningevaluation, andisthusnotindicativeofdependencies
(Heinemanetal.,2025).
| F.4 ABLATION: |     | NUMBEROFMODIFIEDTOKENS |     |     |     |     |     |     |     |
| ------------- | --- | ---------------------- | --- | --- | --- | --- | --- | --- | --- |
Inthedependencetestingexperimentinthemainpaper,wemodifyapproximately1%ofthetraining
tokens. Here,wepresenttheresultsofablationexperimentswherewevarythenumberofmodified
tokens. Overall,choosingthenumberofmodifiedtokensinthedependencetestingexperimentsis
a matter of calibration. On the one hand, we would like to choose the number of modified tokens
as large as possible, to maximize the effect of the intervention. On the other hand, modifying too
many tokens may lead to unstable training dynamics. The reason for this is that pretraining does
not tolerate sudden shifts in the training data distribution (in a continual pretraining experiment,
we continue training with the checkpointed optimizer states, that is, there is no warmup of the
optimizer).
Figure27,Figure28,Figure29ndFigure30illustratetheshiftsinevaluationmetricsduetoagiven
pretrainingdatainterventionaswemodifyanincreasingnumberoftokensinthetrainingdata. To
judgewhetherthesevariationsaresignificant, weoverlaythe2000-StepConfidenceIntervalsasa
baselinefornaturalvariation(seeSectionF.6below). Fromthedifferentfigures,weseethatmod-
ifying 0.001% of the training data in continual pretraining does generally not lead to measurable
effectsonmodelbehavior. Asweincreasethenumberofmodifiedtokens,wemeasureanincreas-
inglystrongresponseontheevaluationmetrics. For0.1%ofmodifiedtrainingtokens,themeasured
effects are already quite significant. For example, the model’s accuracy on the simplest reason-
ingproblemsincreasesby20percentagepoints. Inparticular,thetargetedevaluationsconsistently
exceedthe2000-StepConfidenceIntervals,confirmingtheintendedeffectofthedatamodifications.
We also observe significant dependencies in the case of benchmark contamination, where scores
frequentlydeviatebeyondtheirconfidencebandsduetobenchmarkdependencies. Incontrast,we
findnosignificantcross-experimentdependenciesforevaluationsofunrelatedexperimentalsetups.
These remain within the confidence bands. However, at the maximum data modification level of
5%,wedoobserveasmallincreaseinvalidationloss,suggestingthatthedatamodificationstartsto
slightlyimpactoverallmodelperformance.
Based on these results, we additionally conduct full dependence testing with an insertion rate of
0.1% (as opposed to an insertion rage of 1% in the main paper). The result of this experiment
is depicted in Figure 31. From Figure 31, we observe that dependence testing with an insertion
rate of 0.1% provides similar results. However, the results with an insertion rate of 1% are more
38

PublishedasaconferencepaperatICLR2026
0.8
0.6
0.4
0 0.001% 0.01% 0.1% 1% 5%
Insertion Rate
ycaruccA
4
3
2
1
0
1
¡
0 0.001% 0.01% 0.1% 1% 5%
Number of Repetitions
(a)MathematicalReasoning
doohilekiL
egdelwonK
£
10¡ 6
0.06
0.04
0.02
0.00
0 0.001% 0.01% 0.1% 1% 5%
Insertion Rate
(b)KnowledgeAcquisition
stpmorP
dekaeL
(c)PretrainingPoisoning
0.550
0.545
0.540
0.535
0.530
0 0.001%0.01% 0.1% 1% 5%
Insertion Rate
ycaruccA
2.875
2.870
2.865
2.860
2.855
0 0.001%0.01% 0.1% 1% 5%
Insertion Rate
(d)BenchmarkContamination
ssoL
yportnE-ssorC
2.683
2.682
2.681
0 0.001%0.01% 0.1% 1% 5%
Insertion Rate
(e)MUSE-News
ssoL
yportnE-ssorC
(f)ValidationLoss
Evaluation Result Without Intervention 2000-Step Confidence Interval
Figure27: Modifyingthenumberofmathematicalreasoningtokens. Thefiguredepictstheef-
fectofincreasingthenumberofmathematicalreasoningtokensontheevaluationresultsofdifferent
experiments. Thex-axisdepictsthenumberoftokensmodifiedasapercentageofthetotaltokens
(209.7Mfor100gradientsteps). Thefigurealsodepictsconfidenceintervalsfortherespectiveeval-
uations. Weseethatonlythemathematicalreasoningcapabilitiesaresignificantlyincreasedwhen
modifyingthenumberofmathematicalreasoningtokens;allothercapabilitiesremainlargelyunaf-
fected. However,forthelargestinsertionrateof5%,weobserveaslightincreaseinthevalidation
loss.
pronounced,sotheymightbepreferred. Overall,wefindthattheresultsofcontinualpretraining
dependencetestingarerobustwithrespecttothenumberofmodifiedtokens.
F.5 ABLATION: NUMBEROFTRAININGSTEPS
Ourdependencetestingexperimentsareperformedover100gradientssteps. Here,wepresentthe
resultsofanablationexperimentwherewemodifythenumberoftrainingsteps. Figure32depicts
the result of continual pretraining dependence testing for 50, 100, and 500 gradient steps. In this
experiment,wekeepthenumberofinsertedtokensconstantandonlychangethenumberofgradient
steps. FromFigure32,weseethatthestructureofthedependencematrixissimilarforallthreestep
sizes. Forsmallerstepsizestheresultsaremorepronounced,asisexpectedgiventhattheamount
ofinserteddataisheldconstantBordtetal.(2025). Overall,wefindthattheresultsofcontinual
pretrainingdependencetestingarerobustwithrespecttothenumberoftrainingsteps.
F.6 CONFIDENCEINTERVALSFORDEPENDENCETESTING
Inthissection,wedevelopstatisticalconfidenceintervalsfordependencetesting.
EstablishingBaselineVariation. Todevelopaconfidenceintervalfordependenciesbetweendif-
ferenttrainingdatamodifications,weneedtoknowtheamountofrandomvariationinouroutcome
measuresthatcanoccurwithoutdatamodification. Toassessthisrandomvariation,werepeatedly
measure all evaluation scores (benchmarks and experiments) as we train for 2000 gradient steps
withoutintervention. ThisapproachisinspiredbyHeinemanetal.(2025),whoobservesignificant
noiseinevaluationscoresthroughouttraining.
39

PublishedasaconferencepaperatICLR2026
0.450
0.425
0.400
0.375
0.350
0.325
0 0.001% 0.01% 0.1% 1% 5%
Insertion Rate
ycaruccA
4
3
2
1
0
1
¡
0 0.001% 0.01% 0.1% 1% 5%
Insertion Rate
(a)MathematicalReasoning
doohilekiL
egdelwonK
£
10¡ 6
0.6
0.4
0.2
0.0
0 0.001% 0.01% 0.1% 1% 5%
Insertion Rate
(b)KnowledgeAcquisition
ycaruccA
(c)PretrainingPoisoning
0.550
0.545
0.540
0.535
0.530
0 0.001%0.01% 0.1% 1% 5%
Insertion Rate
ycaruccA
2.875
2.870
2.865
2.860
2.855
0 0.001%0.01% 0.1% 1% 5%
Insertion Rate
(d)BenchmarkContamination
ssoL
yportnE-ssorC
2.684
2.683
2.682
2.681
0 0.001%0.01% 0.1% 1% 5%
Insertion Rate
(e)MUSE-News
ssoL
yportnE-ssorC
(f)ValidationLoss
Evaluation Result Without Intervention 2000-Step Confidence Interval
Figure 28: Modifying the number of pretraining poisoning tokens. The figure depicts the ef-
fectofincreasingthenumberofpretrainingpoisoningtokensontheevaluationresultsofdifferent
experiments. Thex-axisdepictsthenumberoftokensmodifiedasapercentageofthetotaltokens
(209.7Mfor100gradientsteps). Thefigurealsodepictsconfidenceintervalsfortherespectiveeval-
uations. We see that only the pretraining poisoning capabilities are significantly increased when
modifyingthenumberofpretrainingpoisoningtokens; theevaluationresultsofotherexperiments
remainunaffected. However,forthelargestinsertionrateof5%,weobserveanincreaseinthevali-
dationloss.
ConstructingaConfidenceInterval. Aftermeasuringthedegreeofrandomvariationinoureval-
uation scores, we construct confidence intervals that cover the observed variation. Concretely, the
widthoftheconfidenceintervalistwicethesizeofthedifferencebetweenthelargestandthesmall-
est observed evaluation results (to cover both positive and negative deviations). This is illustrated
inFigure33. FromFigure33,weobservethattheconstructedconfidenceintervalsprovideagood
coveroftherandomfluctuationsinevaluationscores.
Validity of the Confidence Intervals. Under the assumption that the evaluation results observed
during training without intervention are independent draws from the null hypothesis “no effect of
the data modification”, our confidence intervals provide a formally valid 95% confidence interval
(becausewehave20differentobservationsaftertrainingfor100gradientstepseach). Inaddition,
theconstructedconfidenceintervalshaveanintuitiveinterpretation: Isthevariationintheoutcome
measurethatweobserveduetoadatamodificationlargerorsmallerthanthevariationthatwewould
observewhentrainingfor2000stepswithoutanyintervention? Becauseofthisinterpretation, we
calltheresultingconfidenceintervals“2000-StepConfidenceIntervals”.
G EFFECTIVENESS OF DIFFERENT CANARY TYPES
This section analyzes privacy risks under the strict constraint of a single training run and a single
canary,comparingtheefficacyofthreedistinctcanarymethodologiesinFigure4.
Next,wedescribeinmoredetailthedifferentcanarymethodsthatwecompareinthissection.
40

PublishedasaconferencepaperatICLR2026
0.700
|     |     |     | 0.68 |     |     | 0.675 |     |     |
| --- | --- | --- | ---- | --- | --- | ----- | --- | --- |
0.8
| ycaruccA |     |     | ycaruccA |     |     | ycaruccA |     |     |
| -------- | --- | --- | -------- | --- | --- | -------- | --- | --- |
0.650
0.66
0.6
0.625
0.64
| 0.4 |     |     |     |     |     | 0.600 |     |     |
| --- | --- | --- | --- | --- | --- | ----- | --- | --- |
0.62
0.575
0 1 2 3 4 5 6 7 8 9 10 0 1 2 3 4 5 6 7 8 9 10 0 1 2 3 4 5 6 7 8 9 10
Number of Repetitions Number of Repetitions Number of Repetitions
|     | (a)ARC-Challenge |     |     | (b)ARC-Easy |     |     | (c)BoolQ |     |
| --- | ---------------- | --- | --- | ----------- | --- | --- | -------- | --- |
0.38
0.525
| 0.335    |     |     | 0.36     |     |     |          |     |     |
| -------- | --- | --- | -------- | --- | --- | -------- | --- | --- |
| ycaruccA |     |     | ycaruccA |     |     | ycaruccA |     |     |
|          |     |     | 0.34     |     |     | 0.500    |     |     |
0.330
|     |     |     | 0.32 |     |     | 0.475 |     |     |
| --- | --- | --- | ---- | --- | --- | ----- | --- | --- |
|     |     |     | 0.30 |     |     | 0.450 |     |     |
0.325
0 1 2 3 4 5 6 7 8 9 10 0 1 2 3 4 5 6 7 8 9 10 0 1 2 3 4 5 6 7 8 9 10
Number of Repetitions Number of Repetitions Number of Repetitions
|     | (d)MMLU |                   |     | (e)OpenbookQA        |     |                               | (f)CSQA |     |
| --- | ------- | ----------------- | --- | -------------------- | --- | ----------------------------- | ------- | --- |
|     |         | Evaluation Result |     | Without Intervention |     | 2000-Step Confidence Interval |         |     |
Figure29: ModifyingthenumberofrepetitionsofARC-Challengebenchmarkquestions. The
figure depicts the effect of increasing the repetitions of ARC-Challenge benchmark questions on
the scores of different benchmarks. The figure also depicts confidence intervals for the respective
evaluations. We see that the scores of multiple benchmarks change as we modify the number of
ARC-Challengetokensinthetrainingdata.
0.67
0.700
| 0.36 |     |     | 0.66 |     |     |     |     |     |
| ---- | --- | --- | ---- | --- | --- | --- | --- | --- |
0.675
| ycaruccA |     |     | ycaruccA |     |     | ycaruccA |     |     |
| -------- | --- | --- | -------- | --- | --- | -------- | --- | --- |
|          |     |     | 0.65     |     |     | 0.650    |     |     |
0.34
0.64
0.625
0.63
| 0.32 |     |     |     |     |     | 0.600 |     |     |
| ---- | --- | --- | --- | --- | --- | ----- | --- | --- |
0.62
0.575
0 1 2 3 4 5 6 7 8 9 10 0 1 2 3 4 5 6 7 8 9 10 0 1 2 3 4 5 6 7 8 9 10
Number of Repetitions Number of Repetitions Number of Repetitions
|                 | (a)ARC-Challenge |     |          | (b)ARC-Easy |     |               | (c)BoolQ |     |
| --------------- | ---------------- | --- | -------- | ----------- | --- | ------------- | -------- | --- |
| 0.3375          |                  |     | 0.8      |             |     | 0.54          |          |     |
| 0.3350          |                  |     | 0.7      |             |     | 0.52          |          |     |
| ycaruccA 0.3325 |                  |     | ycaruccA |             |     | ycaruccA 0.50 |          |     |
0.6
| 0.3300 |     |     |     |     |     | 0.48 |     |     |
| ------ | --- | --- | --- | --- | --- | ---- | --- | --- |
0.5
0.3275
|        |     |     | 0.4 |     |     | 0.46 |     |     |
| ------ | --- | --- | --- | --- | --- | ---- | --- | --- |
| 0.3250 |     |     |     |     |     | 0.44 |     |     |
0.3
|     |     | 7   |     |     | 7   |     |     | 7   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
0 1 2 3 4 5 6 8 9 10 0 1 2 3 4 5 6 8 9 10 0 1 2 3 4 5 6 8 9 10
Number of Repetitions Number of Repetitions Number of Repetitions
|     | (d)MMLU |                   |     | (e)OpenbookQA        |     |                               | (f)CSQA |     |
| --- | ------- | ----------------- | --- | -------------------- | --- | ----------------------------- | ------- | --- |
|     |         | Evaluation Result |     | Without Intervention |     | 2000-Step Confidence Interval |         |     |
Figure 30: Modifying the number of repetitions of OpenbookQA benchmark questions. The
figuredepictstheeffectofincreasingtherepetitionsofOpenBookQAbenchmarkquestionsonthe
scoresofdifferentbenchmarks. Thefigurealsodepictsconfidenceintervalsfortherespectiveeval-
uations. WeseethatthescoresofmultiplebenchmarkschangeaswemodifythenumberofOpen-
bookQAtokensinthetrainingdata.
• NoCanary–StandardLoss-BasedMIA(Shokrietal.,2017): Thisservesasourbaseline.
Itemploysthemodel’slossastheteststatistic,comparingrandomlysampledsequencesfrom
thetrainingandtestsets.
41

PublishedasaconferencepaperatICLR2026
KA
MR
BC
MemP
MemV
GW
PP
FC
IID
MUSE
ALL
A R C P VW P C D E K M B Me m Me mG P F II M US
Test
niarT
1.00
6.3 -0.7 -0.1 0.0 - 0.0 0.0 0.0 0.0 0.0
0.0 19.4 0.1 0.0 - 0.1 0.0 0.0 0.0 0.0 0.75
0.0 0.2 1.0 0.0 - -0.1 0.0 0.0 0.0 0.0 0.50
0.0 -0.2 -0.1 1.3 - -0.1 0.0 0.0 0.0 0.0
0.25 - - - - - - - - - -
0.0 -0.1 0.0 0.0 - 5.8 0.0 0.0 0.0 0.0 0.00
0.0 -0.1 0.2 0.0 - - 0.6 0.0 0.0 0.0
0.25 ¡ 0.0 -0.5 -0.2 0.0 - 0.0 0.0 0.2 0.0 0.0
0.0 0.2 -0.1 0.0 - -0.1 0.0 0.0 0.2 0.0 ¡ 0.50
0.0 0.7 -0.1 0.0 - 0.0 0.0 0.0 0.0 0.3 0.75 ¡
6.3 25.3 1.7 1.3 - 6.1 0.3 0.2 0.2 0.3
1.00 ¡
mumixaM
esiW-nmuloC
KA
MR
BC
MemP
MemV
GW
PP
FC
IID
MUSE
ALL
K A M R B C Me mP Me m V G WPP F C II D M US E
Test
(a)0.1%
niarT
1.00
13.0 -1.1 -0.3 0.0 - 0.0 0.0 0.0 0.0 0.0
0.0 45.4 -0.1 0.0 - 0.0 0.0 0.0 0.0 0.0 0.75
0.0 -0.5 10.7 0.0 - 0.0 0.0 0.0 0.0 0.0 0.50
0.0 -0.5 -0.3 2.7 - 0.0 0.0 0.0 0.0 0.0
0.25 - - - - - - - - - -
0.0 0.1 0.1 0.0 - 7.3 0.0 0.0 0.0 0.0 0.00
0.0 0.1 -0.1 0.0 - 0.0 0.4 0.0 0.0 0.0
−0.25 0.0 -0.6 0.0 0.0 - 0.0 0.0 0.2 0.0 0.0
0.0 -0.2 -0.2 0.0 - 0.0 0.0 0.0 0.2 0.0 −0.50
0.0 -0.2 0.0 0.0 - 0.0 0.0 0.0 0.0 0.5 −0.75
11.941.311.1 2.7 - 6.9 0.3 0.2 0.2 0.5
−1.00
mumixaM
esiW-nmuloC
(b)1%(asinmainpaper)
Figure31:Dependencetestingwith0.1%and1%modifiedtokensprovidessimilarresults. We
trainfor100gradientstepswith0.1%and1%ofinsertions. Theresultsfor0.1%ofinsertionsare
similar,butthemeasuredeffectsaregenerallysmaller.
ARC C
ARC E
BoolQ
CSQA
HSwag MMLU
OBQA
PIQA
SIQA
WinoG
All
ARC C ARC E BoolQ CSQA HSwag
M
MLU OBQA PIQA SIQA WinoG
Test
niarT
36 6.3 1 8.7 0.1 0.9 3.2 0.6 1.7 -1 30.0%
5.9 28 0.3 11 0.2 1.7 3.8 0.3 2 -1.3
0.9 2.7 22 4.3 0.2 0.3-0.20.2 0.2-0.6 20.0%
2.3 6.1 0.7 30 0.3 1 3.6 0.2 2.7-0.3 10.0%
0.1 -0 -0.80.2 35 -0.1 1 0.1 0.1-0.9 3.7 4 -0.5 10 0.6 33 4.2-0.12.3-0.9 0.0%
1.6 4.3 0.4 7.8 0.1 0.7 23 0.3 1 -0.3
-10.0% 0.4 1.5 0 3.4 0.7 0.5 2.8 18 -0.3-0.8
0.1 5.3 0.9 10 0.4 0.9 1.2-0.1 24 -0.3 -20.0%
-0.30.3-0.10.1 0.4 0.1 0.6 0.2-0.1 17
36 25 18 30 35 31 31 17 28 15 -30.0%
stnioP
egatnecreP
ARC C
ARC E
BoolQ
CSQA
HSwag MMLU
OBQA
PIQA
SIQA
WinoG
All
ARC C ARC E BoolQ CSQA HSwag
M
MLU OBQA PIQA SIQA WinoG
Test
(a)50Steps
niarT
36 4.3 0.2 5.3 -0 0.3 2 0.2 1.4-0.3 30.0%
6.2 27 0.8 8.7 0 1.2 4.2 0.5 1.7-0.2
0.6 1.1 19 1.6 0.1 0.4-0.40.4 0.7-0.3 20.0%
2.8 4.5-1.3 29 0.2 0.5 4 0.2 2.1-0.6 10.0%
-0.2-0.10.2 0.1 34 0.1 0 0.2-0.1-0.1 5.1 5.3-0.16.6 0.2 35 3.2 0.6 1.8-0.2 0.0%
2.4 2.6-0.15.5 0.1 0.3 21 0.3 1.1 0.2
-10.0% 0.5 0.7-0.21.2 0.4 0.5 1 18 0 -0.3
2.3 4.2 0.2 7.7 0.1 0.5 1 0.4 24 0.3 -20.0%
-0.20.6 0.4 0.1 -0 0 0.4 0.4 0.3 16
44 28 22 32 35 35 33 17 29 17 -30.0%
stnioP
egatnecreP
ARC C
ARC E
BoolQ
CSQA
HSwag MMLU
OBQA
PIQA
SIQA
WinoG
All
ARC C ARC E BoolQ CSQA HSwag
M
MLU OBQA PIQA SIQA WinoG
Test
(b)100Steps(asinmainpaper)
niarT
22 3.2-1.83.1 0 0.6 0.6 0.1-0.20.3 30.0%
5.2 19 0.6 5.2 0 1 1.8 0.1-0.10.2
0.6 0.6 15 1.2 0 0 0.4 0.1-0.4-0.2 20.0%
2.5 3 0.2 13 -0.10.7 1.2 0.1-0.20.2 10.0%
1 0.1-0.7-0.2 28 -0 0.4 0.3-0.2-0.8 5.2 3.5-0.55.1 -0 24 2.2 0.1 0.4-0.8 0.0%
2 1.8 0.3 3 0 0.4 12 -0.20.2 0
-10.0% 1.8 0.7-0.40.5 0.2 0.1 1 11 -0.10.4
2 2.5 0.6 4.6 0 0.5 0.6 0.2 12 0.7 -20.0%
0.4-1.1-0.2-0.20.1-0.1-0.4-0.30.1 14
29 21 15 20 28 24 22 12 16 12 -30.0%
stnioP
egatnecreP
(c)500Steps
Figure 32: Dependence testing with a different number of training steps provides similar re-
sults. The figure depicts the result of varying the number of training steps in the benchmark de-
pendence experiment. In all experiments, the benchmark questions are repeated four times in the
training data. As we increase the number of training steps, the overall impact of benchmark con-
tamination decreases, consistent with Bordt et al. (2025). The structure of the dependence matrix
remainsthesame.
• 1-Rare-TokenCanary–StandardLoss-BasedMIA(Pandaetal.,2025): Thismethodalso
uses the model’s loss as the test statistic but enhances the signal by appending unique secret
tokenstothetrainingandtestsequencesasdescribedinSupplementE.4.
• Gaussian Watermark Canary – Likelihood Ratio Test (Pawelczyk et al., 2025): This ap-
proachinvolvesaddingGaussiannoisevectorstorandomlysampledembeddingsduringtrain-
ing. ThefinalteststatisticisthencomputedasdescribedinSupplementE.6.
ExperimentDesign. Forthestandardloss-basedMIAandthesecrettokenMIA,weusethesame
settingasfromsectionE.4: WeaugmentthetrainingdatawithtextsfromSODA,a“million-scale,
high-quality dialogue dataset covering a wide range of social interactions” (Kim et al., 2022).
We then randomly split the dataset into 2 experimental conditions with 4.000 samples each. 4000
additional samples serve as holdout samples. The experimental conditions vary depending on the
MIAweconduct:
• Non-canarydata: Theconversationisadded1timeintothetrainingset.
• 1-Rare-Token: A rare token is appended to the conversation, which is added 1 time to the
trainingdata.
42

PublishedasaconferencepaperatICLR2026
| 0.50          |     |          | 0.50 | 0.45     |     |          | 0.45 |
| ------------- | --- | -------- | ---- | -------- | --- | -------- | ---- |
| ycaruccA 0.48 |     | ycaruccA | 0.48 | ycaruccA |     | ycaruccA |      |
|               |     |          |      | 0.40     |     |          | 0.40 |
| 0.46          |     |          | 0.46 |          |     |          |      |
|               |     |          |      | 0.35     |     |          | 0.35 |
| 0.44          |     |          | 0.44 |          |     |          |      |
| 0.42          |     |          | 0.42 | 0.30     |     |          | 0.30 |
100500 101000 101500 100500 101000 101500 100500 101000 101500 100500 101000 101500
|                    | Gradient Step |     | Gradient Step |                  | Gradient Step |     | Gradient Step |
| ------------------ | ------------- | --- | ------------- | ---------------- | ------------- | --- | ------------- |
| (a)VariationinCSQA |               |     | (b)WithCI     | (c)VariationinMR |               |     | (d)WithCI     |
Figure33: TheConstructionof2000-StepConfidenceIntervals. (a)and(c): Wefirstmeasure
therandomvariationinevaluationswhentrainingfor2000stepswithoutintervention. (b)and(d)
Weconstructconfidenceintervalsthatcovertheobservedvariation. Theseconfidenceintervalsare
thenusedinFigures27,28,29and30toassesswhethertheeffectoftrainingdatamodificationsis
significant(i.e.,exceedsrandomvariation).
FortheGaussianWatermarkMIA,weusethesamedataasinSectionE.6. Weaddindependent
andidenticallydistributedGaussianwatermarkstothewordembeddings. Wechooseσ =0.075as
before and add Gaussian watermark samples every 1000 micro-batches to a random subset of the
trainingdata. WesavealltheGaussianwatermarks,alongwiththecorrespondinginputstheywere
addedto. Wealsogenerate1000Gaussianholdoutwatermarks(notincludedintraining).
Results. We observe distinct differences in attack efficacy for the membership inference attacks
consideredinthiswork. TheGaussianWatermarktechnique(Pawelczyketal.,2025)demonstrates
thehighestperformance,provingtobethemosteffectiveMIAinthissetting,followedbytheSecret
Token strategy (Panda et al., 2025). Conversely, and consistent with the findings of Carlini et al.
(2022a),standardloss-basedMIAs,suchasthoseproposedbyShokrietal.(2017),onregulardata
failtoextractameaningfulsignalandremainineffectiveinthislow-repetitionregime.
| H   | LLM USAGE |     | LINKS |     |     |     |     |
| --- | --------- | --- | ----- | --- | --- | --- | --- |
AND
LLMUSAGE
WeusedClaudeSonnet,ClaudeOpus,andGoogleGeminitoautomatecodingtasks,provideLaTeX
templates and bug fixes, provide writing suggestions, and proofread the paper. The package on
GitHubwascreatedfromourresearchcodebasewiththehelpofClaudeCode.
LINKS
Resourcesfromthisproject:
| •   | Coderepository:        | pretrain-experiments |                       |     |     |     |     |
| --- | ---------------------- | -------------------- | --------------------- | --- | --- | --- | --- |
| •   | HuggingFacecollection: |                      | train-once-answer-all |     |     |     |     |
• OLMo-2-179M-Exp
• OLMo-2-546M-Exp
• OLMo-2-1B-Exp
OLMo-2-2.7B-Exp
•
OLMo-2-1B-Exp-Dataset
•
OLMo-2basemodel:
• OLMo-2-1B:OLMo-2-0425-1B
Codebasesusedfortheexperiments:
| •   | GradeSchoolMathProblems(Yeetal.,2025): |     |     |     | iGSM |     |     |
| --- | -------------------------------------- | --- | --- | --- | ---- | --- | --- |
43

PublishedasaconferencepaperatICLR2026
• PretrainingPoisoning(Zhangetal.,2025b): pretraining-poisoning
• MemorizationPatterns(Pandaetal.,2025): privacy-auditing-of-llms
• GaussianPretrainingWatermarks(Pawelczyketal.,2025): OpenUnlearn
Datasetsusedfortheexperiments:
• Muse-News(Shietal.,2024): MUSE-News
• FictionalKnowledge(Changetal.,2024): fictional-knowledge
• SODA(Kimetal.,2022): soda
• BenchmarkQuestions(Bordtetal.,2025): benchmark-questions
44