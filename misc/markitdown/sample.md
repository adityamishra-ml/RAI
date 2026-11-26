PublishedasaconferencepaperatICLR2026
THERE IS NO VAE: END-TO-END PIXEL-SPACE GEN-
ERATIVE MODELING VIA SELF-SUPERVISED PRE-
TRAINING
JiachenLei1 KeliLiu1 JuliusBerner2 HaimingYu1 HongkaiZheng2
JiahongWu1∗ XiangxiangChu1
1AMAP,AlibabaGroup,2Caltech
ABSTRACT
Pixel-space generative models are often more difficult to train and generally un-
derperform compared to their latent-space counterparts, leaving a persistent per-
formanceandefficiencygap.Inthispaper,weintroduceanoveltwo-stagetraining
frameworkthatclosesthisgapforpixel-spacediffusionandconsistencymodels.
In the first stage, we pre-train encoders to capture meaningful semantics from
cleanimageswhilealigningthemwithpointsalongthesamedeterministicsam-
pling trajectory, which evolves points from the prior to the data distribution. In
the second stage, we integrate the encoder with a randomly initialized decoder
and fine-tune the complete model end-to-end for both diffusion and consistency
models. Our framework achieves state-of-the-art (SOTA) performance on Ima-
geNet. Specifically,ourdiffusionmodelreachesanFIDof1.58onImageNet-256
and 2.35 on ImageNet-512 with 75 number of function evaluations (NFE) sur-
passingpriorpixel-spacemethodsandVAE-basedcounterpartsbyalargemargin
in both generation quality and training efficiency. In a direct comparison, our
model significantly outperforms DiT while using only around 30% of its train-
ingcompute. Furthermore,ourconsistencymodelachievesanimpressiveFIDof
8.82 on ImageNet-256, significantly outperforming its latent-space counterparts.
This marks the first successful training of a consistency model directly on high-
resolutionimageswithoutrelyingonpre-trainedVAEsordiffusionmodels. Our
codesareavailableat: https://github.com/AMAP-ML/EPG
Figure 1: (Left) Our diffusion model achieves SOTA performance while maintaining significant
inference efficiency. The x-axis indicates the log-scaled GFLOPs for generating an image. The
bubblesizedenotesnumberofmodelparameters.(Right)Imagesgeneratedbyourdiffusionmodel.
∗CorrespondingAuthor
1

PublishedasaconferencepaperatICLR2026
1 INTRODUCTION
Diffusion-basedgenerativemodelshavebecomethecornerstoneofmodernimagesynthesis. This
familyincludesbothtraditional,iterativediffusionmodels(Hoetal.,2020;Songetal.,2021;Karras
et al., 2022) and more recent one/few-shot generators like consistency models (Song et al., 2023;
Geng et al., 2025; Lu & Song, 2025) and flow maps (Boffi et al., 2025). Much of their success
on high-resolution tasks relies on training in a compressed latent space (Rombach et al., 2022) of
pre-trained VAEs (Kingma & Welling, 2013). However, this reliance on VAEs introduces its own
set of significant challenges. Firstly, training the VAE itself is difficult due to the need to balance
compressionwithhigh-fidelityreconstruction. Besides,evenwhentrainedproperly,theVAEoften
producesimperfectreconstructionsforlatentsfarfromthetrainingset. Whilepre-trainingtheVAE
on massive datasets can mitigate this, it still induces a permanent performance bottleneck, as the
generativemodel’sabilitytoadapttonewdataisalwayslimitedbytheVAE’sfixedcapacity.
TosimplifytheoveralltrainingpipelineandbypasstheperformancebottleneckofVAEs,numerous
works(Jabrietal.,2023;Hoogeboometal.,2023;Hoetal.,2021;Dhariwal&Nichol,2021)have
explored training diffusion models directly on raw pixels, developing specialized model architec-
tures (Jabri et al., 2023) or training techniques (Hoogeboom et al., 2023). Despite these efforts,
nonehaveachievedtrainingperformanceandinferenceefficiencycomparabletoVAE-basedmeth-
odsprimarilyduetothehighcomputationalcostoriginatingfromthemodelbackboneortheslow
convergencerate,representingthetwomajorchallengesofoperatinginpixelspace.
In our work, we aim at addressing these challenges to bridge the performance and efficiency gap
between pixel-space training and its latent-space counterparts. We take inspiration from self-
supervised learning (SSL) approaches: the encoder served as general visual semantic learner and
decoderastask-specificpredictionhead(Heetal.,2021;Chenetal.,2021;Chen&He,2020). This
decomposition significantly improves training efficiency and model performance in downstream
tasks. Motivatedbythis,wehypothesizethattheencoder-decoderroleindiffusion-basedgenerative
modelscanalsobedecomposedinasimilarway. Specifically,weargueencodersindiffusion-based
generative models primarily learn high-level visual semantics from noisy inputs and the decoders
actaslow-levelpixelgeneratorsconditionedonencoderrepresentations.
As a result, we decompose the training paradigm into two separate stages as in SSL. During pre-
training, the encoder captures meaningful visual semantics from images at varying noise levels.
NotethatthisisdifferentfromtheGaussiannoisedataaugmentationutilizedinSSL,asthenoise
levelfollowspre-defineddiffusionschedulesandismuchhigherthantheoneusedinaugmentation.
Subsequently, afterpre-training, thedecoderisfine-tunedend-to-endwiththeencoderundertask-
specificconfigurationsandpredictspixelsgivenrepresentationsfromtheencoder. Thisframework
endowsthemodelwithsoliddiscriminativecapabilityatthestartoftraining,whileofferingamore
flexible way for it to adapt learned representations to contain detailed visual semantics, which is
preferable in generative tasks. However, designing such a pre-training method is non-trivial, as
typicalvisuallearningmethodsstruggleinlearningmeaningfulsemanticsfromimageswithlarger
noise levels. In particular, directly utilizing SSL as a pre-training method is ineffective, due to its
representationcollapseonimagesofstrongnoise.
Toaddressthis,byextendingtheideaofrRCM(Leietal.,2025),wepre-trainencoderstocapture
visualsemanticsfromcleanimageswhilealigningthemwithcorrespondingpointsonthesamede-
terministicsamplingtrajectory,whichevolvespointsfrompureGaussiantothedatadistribution. In
practice,thisisrealizedbymatchingimageswithsharednoisebutdifferentnoiselevelsasincon-
sistencytuning(Songetal.,2023). Thispre-trainingapproachreformulatesrepresentationlearning
onnoisyimagesasagenerativealignmenttask, connectingfeaturesofnoisysamplestotheirpro-
gressivelycleanerversions. Subsequently,giventhepre-trainedencoders,wefine-tuneitalongside
arandomlyinitializeddecoderinanend-to-endmannerundertask-specificconfigurations.
To verify the effectiveness of our method, we conduct thorough experiments on ImageNet dataset
without relying on any external models. We focus on two distinct downstream generative tasks:
training diffusion and consistency models. Built upon pre-trained weights, our diffusion model
achieves a SOTA FID of 1.58 on ImageNet-256 and 2.35 on ImageNet-512 with 75 NFEs, sur-
passingpriorandconcurrentpixel-spacemethodsbyalargemargininbothgenerationqualityand
efficiency. Besides,weclosethegapwiththedominantlatent-spaceparadigmandachieveperfor-
mancethatsurpassesleadinglatentdiffusioncounterparts,suchasDiT(Peebles&Xie,2023)and
2

PublishedasaconferencepaperatICLR2026
SiT(Maetal.,2024),whileusingapproximately30%ofitstrainingcompute. Moreover,ourcon-
sistencymodelachievesaremarkableFIDscoreof8.82inasinglegenerationstep,demonstrating
superiorperformanceandtrainingefficiencycomparedtothelatent-spacecounterparts. Thisresult,
tothebestofourknowledge,marksthefirsttimeaconsistencymodelhasbeensuccessfullytrained
directly on ImageNet-256 without utilizing pre-trained VAEs or diffusion models. While we rely
onanSSLpre-training,thisissignificantlymoreefficientandshowsapromisingwayofstabilizing
consistencymodeltraining.
Ourcontributionscanbesummarizedasfollows:
i. We propose a novel training framework that enables efficient, performant, and scalable pixel-
spacegenerativemodelinginhighresolution. Byidentifyingthesemanticrolesoftheencoder
and decoder, we establish that training a diffusion model can be framed as a self-supervised
learningproblem,similartotraininganimageclassifier. Moreover,ourempiricalresultsvali-
datethatthekeytosuccessfulpixel-spacegenerationisthehigh-qualitysemanticrepresentation
thatistemporallyconsistentacrossnoiselevels.
ii. OurEnd-to-endPixel-spaceGenerativemodel(EPG)demonstratesstate-of-the-artresultsfor
pixel-space generation on ImageNet dataset. For the first time, it closes the performance and
efficiency gap with leading VAE-based counterparts. Besides, to the best of our knowledge,
we are the first to achieve strong generation performance on ImageNet-256 with consistency
models directly trained in pixel space and without relying on pre-trained VAEs or diffusion
models.
iii. IntermsofbothGFLOPsandtrainingtime,ourmodel,builtonVisionTransformer(Vaswani
etal.,2017),maintainssignificantcomputationalefficiencyacrossdifferentresolutions. Thisis
achievedbyfixinginputtokenlengththroughproportionallyadjustingthepatchsizeasimage
resolutionincreasese.g.,16×16onImageNet-256and32×32onImageNet-512.
2 BACKGROUND
In this section, we introduce necessary backgrounds on diffusion models and consistency models.
Letp (x)denotetheprobabilitydensityoftargetdatax,p (x)theprobabilitydensityofx(t),
data t
x(0) ∼ p (x). Diffusionmodels(DM)approximatep bylearningtoreverseapre-defined
data data
forwardstochasticdifferentialequation(SDE)thatgraduallytransportspointsx(0)fromp (x)
data
to a prior distribution. The corresponding reverse SDE generate samples by evolving points from
the prior distribution back to the data distribution, guided by the score function ∇ logp (x). To
x t
estimate the score, diffusion models train a neural network s (x(t),t) using the objective (Karras
θ
etal.,2022)
(cid:20) (cid:21)
argminE λ(t)∥s (x(t),t)−x(0)∥2 . (1)
θ
θ
Here, λ(t) is a scalar weighting function. In our work, following EDM (Karras et al., 2022), we
√
definetheforwardprocessasdx = 2tdw,t ∈ [0,T],T = 80. wisthestandardWienerprocess.
√
The corresponding reverse SDE can be depicted by: dx = −2t∇ logp (x) + 2tdw¯ with w¯
x t
beingastandardWienerprocessthatflowsbackwardsintime. AkeypropertyofthereverseSDEis
theexistenceoftheprobabilityflow(PF)ordinarydifferentialequation(ODE)thatsharesthesame
marginaldistributionp (x)
t
dx=−t∇ logp (x). (2)
x t
Letf(x(t),t)denotethesolutionof equation2fromtto0
(cid:90) 0
f(x(t),t)=x(t)+ −s∇ logp (x)ds. (3)
x s
t
Diffusionmodelsgeneratesamplesbysolving equation3numericallyoverdiscretetimeintervals.
Asaresult,itrequiresmultiplefunctionevaluations,incurringheavycomputationalcost.
Consistency models (CM) (Song et al., 2023) address this sampling inefficiency through directly
approximatingthetrajectoryendpointf(x(t),t)withaneuralnetworkf (x(t),t),whichistrained
θ
byenforcingtheself-consistencycondition: f (x(t),t)=f (x(s),s),t,s∈[0,T]. Notethatx(t)
θ θ
3

PublishedasaconferencepaperatICLR2026
Stop grSatdop grad Align Align PredictPerde d𝒙i#c # t ed 𝒙## Co L m o p ss uteC o L m o p ss ute
ProjecPtoror j𝐿e!ct!or 𝐿!! ProbjecPtorrob j𝐿e!ctor 𝐿!
Align Align
DecodeDr e𝐷c!o der 𝐷!
Stop graSdtop grad
b bb b FeaturesFeatures
EncodEenrc𝐸o!d!er𝐸!! EncodEern 𝐸co!d er 𝐸! EncodeErn 𝐸c#o$d(&e)r 𝐸#$(&)
b bb b
EncodeEr n𝐸c!o der 𝐸!
b bb b b b
Augme ( An 𝒚 tue ! gd , m 𝒚 d " ea () nt 𝒚 ate ! pd , a 𝒚 di " ras ) ta pairs TemporTael ( lmy 𝒙 p ( a ! od , rj 𝒙 aal ( c ( l ! ey 𝒙 " n #( at! ) dd , j 𝒙 aat ( ca! e "pn #at ) idrsata pairs (𝑡",𝒙#" ()𝑡",𝒙 A #" dd ) noisAeddn 𝒙 o # i # s e 𝒙##
(a) Pre-trainencoderE θ . (b) Simpleend-to-endfine-tuning.
Figure 2: Overview of our framework. During pre-training, we train encoder by learning visual
semantics (blue branch) and aligning them along ODE sampling trajectories (yellow branch). θ−
istheexponentialmovingaverageofθ,andsg isthestopgradientoperation. Afterpre-training,
we discard the projector and train E along side a randomly initialized decoder D in an end-to-
θ θ
endmannerunderspecificgenerativetrainingsettings(e.g.,denoisingorconsistencytraining). The
encoderE mapsnoisyimagesintofeatures,whicharethenreconstructedintocleanpixelsbythe
θ
decoderD . Inourwork,wechoosevisiontransformerasourbackbone.
θ
andx(s)lieonthesamePFODEtrajectoryandf satisfiestheboundarycondition: f (x(0),0)=
θ θ
x(0). Toensurethis,priorworksparameterizef as
θ
f (x(t),t)=c (t)x(t)+c (t)F (x(t),t), (4)
θ skip out θ
wherec (t)andc (t)arescalarfunctionsandsatisfyc (0)=1,c (0)=0.CMsdiscretize
skip out skip out
thetimehorizonintoN−1non-overlappingtimeintervals{t }N−1,t ∈[σ *,T],andoptimize
n n=0 n min
thefollowingconsistencytrainingobjective,whichminimizesametricbetweenadjacentpointson
thePFODEsamplingtrajectory
argminE(cid:2)
λ(t)d(f (x ,t ),f (x ,t ))
(cid:3)
, (5)
θ tn n sg(θ) tn−1 n−1
θ
wheredisadistancemetric, sg meansstopgradientoperation, x ,x areadjacentpointson
tn tn−1
the same PF ODE trajectory. During training, x is sampled from the forward SDE given clean
tn
imagex . x issampledbyfollowingequation2,yetthescoreatx isnecessarybutunknown
t0 tn−1 tn
duringtraining. Toaddressthis,onecaneitherutilizeapre-traineddiffusionmodel,orleveragethe
unbiasedestimator−E[xt
t
−
2
x|x
t
](Songetal.,2023)toapproximatethescorevalue, meaningthat
∇ logp (x)≈−(x −x)/t2. Asaresult,accordingto equation2,x canbeapproximatedby
x t t tn−1
x =x +t ϵ, (6)
tn−1 t0 n−1
wherethenoiseϵisthesameperturbationusedwhencreatingx . Inourwork,wesamplex
tn tn−1
byfollowingequation6withoutrelyingonanytraineddiffusionmodels. Tofurtherimprovemodel
performance,iCT(Song&Dhariwal,2023)proposesannealingthediscretizationstepsN following
a pre-defined discretization schedule, which increases N step-wisely according to training steps.
With an initially small N, this approach reduces the gradient variance at higher noise levels and
accelerate the model convergence speed at small diffusion time steps, providing solid supervising
signalsforaligningpredictionsonimagesofstrongnoisemagnitude.
ECT(Gengetal.,2025)extendstheaboveframeworkbyadditionallytakingadvantageoftrained
diffusion model weights to initialize f , and trains f on continuous time intervals. To produce
θ θ
paired noisy samples (x(t),x(r)), r,t ∈ [σ ,T], they sample t from a predefined distribution
min
p(t)andderiver withadeterministicmappingfunctionp(r|t). Astrainingproceeds,theratior/t
gradually increases and approximates 1.0. This reduces early-stage variance of equation 5, while
reducingthebiasasr/tbecomeslarger,ultimatelyimprovingmodelgenerationquality.
*Theσ ischosensuchthatp (x)≈p (x)andx canbeapproximatelyseenassamplesfrom
min σmin data t0
thedatadistributionp (x).
data
4

PublishedasaconferencepaperatICLR2026
3 METHOD
3.1 OVERVIEW
In this section, we first formalize the core principles of our pre-training method and subsequently
introducethefine-tuningstage. BuildinguponthediffusionframeworkestablishedinSection2,we
adheretotheSDEformulationsandnotationalconventionsdefinedtherein.
3.2 REPRESENTATIONCONSISTENCYLEARNING
Specifically,thepre-trainingobjectiveiscomposedoftwocomponents:acontrastivelossthatfacil-
itatessemanticlearning,andarepresentationconsistencylossthatenforcesalignmentofsemantics
acrosspointsonthesameODEtrajectory. Bothobjectivesareintheformoftheequation5,while
adoptingtheNT-Xent(Chenetal.,2020)asthedistancemetric. Formally,theNT-Xentmetricfor
bothtermscanbewrittenas
exp(q·q+/τ)
|     | d (q,q+)=−log |     |              |             | ,   | (7) |
| --- | ------------- | --- | ------------ | ----------- | --- | --- |
|     | NT-Xent       |     |              | (cid:80)    |     |     |
|     |               |     | exp(q·q+/τ)+ | exp(q·q−/τ) |     |     |
q−
| isanencodedsample,withq+ |     |     | andq−                                          |     |     |     |
| ------------------------ | --- | --- | ---------------------------------------------- | --- | --- | --- |
| whereq                   |     |     | representingitspositiveandnegativecounterparts |     |     |     |
respectively. Forthecontrastiveloss,thepositivepairsareconstructedthroughdataaugmentation,
whileothersamplesinthebatcharetreatedasnegatives. Therepresentationconsistencylossuses
temporally adjacent points along the ODE trajectory as positive pairs, e.g., (x ,x ), while
|     |     |     |     |     | tn  | tn−1 |
| --- | --- | --- | --- | --- | --- | ---- |
adjacentpointsfromdifferenttrajectoriesserveasnegatives,e.g.,(x ,x′ ). Thetemporaldata
|     |     |     |     | tn  | tn−1 |     |
| --- | --- | --- | --- | --- | ---- | --- |
pairsiscraftedfollowingequation6asdiscussedinSection2. Asaresult,theoverallpre-training
objectivecanbeformallydepictedas
| (cid:20) |     |     |     |     |     | (cid:21) |
| -------- | --- | --- | --- | --- | --- | -------- |
E
| d       | (L (E (y ,t | )),L (E (y | ,t )))+d    | (E (x ,t | ),E (x     | ,t )) , |
| ------- | ----------- | ---------- | ----------- | -------- | ---------- | ------- |
| NT-Xent | θ θ 1 0     | θ− θ−      | 2 0 NT-Xent | θ tn n   | sg(θ) tn−1 | n−1     |
(cid:124) (cid:123)(cid:122) (cid:125) (cid:124) (cid:123)(cid:122) (cid:125)
|     | ContrastiveLoss |     |     | RepresentationConsistencyLoss |     |     |
| --- | --------------- | --- | --- | ----------------------------- | --- | --- |
(8)
| θ   |     |     |     |     |     | (y ,y ) |
| --- | --- | --- | --- | --- | --- | ------- |
where denotes model parameter and is updated to minimize the above objective, 1 2 are
augmentedviewsofx,E θ− andE aretargetmodelsusedwhencomputingcorrespondingloss
sg(θ)
term. θ− denotes exponential moving average of θ, respectively. L is projector layer, a 3-layer
θ
MLP,n∼U(0,N),andλ(t)=1.
Figure2aillustratesthepre-trainingframework,whichfeaturesthreebranches: asemanticlearning
branch (E and L ), an online branch (E and L ), and a semantic alignment branch (E ).
| θ−  | θ−  |     | θ θ |     |     | sg(θ) |
| --- | --- | --- | --- | --- | --- | ----- |
The input of each encoder includes a learnable token [CLS], a time condition token, and image
tokens. Notably,theonlinemodelE encodesbothaugmentedsamplesandnoisysamplesx that
|     |     | θ   |     |     |     | tn  |
| --- | --- | --- | --- | --- | --- | --- |
containmorenoisesduringeachstep. Whencomputinglosses,bothcontrastiveandrepresentation
consistency loss utilize model outputs at the class token position, while contrasting the projector
outputsandencoderoutputsrespectively.
A core design of the original pre-training framework involves annealing EMA coefficient of θ−
following a manually designed schedule. This mechanism aims to regulate the learning rate of
representations on clean images, mitigating the challenges of aligning them with noisy samples at
large diffusion time steps, critical for representation quality at high noise levels. This philosophy
parallels consistency model training, where consistency at small time steps governs behavior at
largersteps(Song&Dhariwal,2023). However,thisapproachintroducesintricatelycoupledhyper-
parametersandabrittletrainingprocess, whereevenminordeviationsfromtheprescribedconfig-
urationrisktrainingcollapse. Asaresult,suchfragilityposesasignificantbarriertoadaptationin
imagegenerationtasks,whereachievingbettergenerationqualitydemandsgreaterhyperparameter
flexibility.
Incontrast,thetemperaturevalueτ inrepresentationconsistencylossintuitivelyplaysapivotalrole
indeterminingthelearnedrepresentationqualityonnoisyimages. Specifically,asmallτ enforces
strong separability between samples on distinct PF ODE trajectories while tightly aligning points
within the same trajectory to their clean-image endpoints. To begin with, we set the temperature
valueto0.1,achievingdownstreamperformancecomparabletoourfinalresultsHowever,itsearly
training exhibits transient instability. We speculate this is because the gradient signals from noisy
5

PublishedasaconferencepaperatICLR2026
samplesintroducesbiasasthemodellacksmeaningfulfeaturestoreconcilealignment. Tomitigate
this, we implement a linear interpolated temperature schedule: τ(t) = τ ∗(1−t)+τ ∗t, with
1 2
τ ≤τ ,t∈[0,1],leadingtoaloosealignmentforpointsatlargetimesteps.Astrainingprogresses,
1 2
τ converges to τ via a cosine schedule. Crucially, this schedule operates independently of other
2 1
hyper-parameters. Whilethisdesignresolvespotentialearly-stageinstability, weemphasizethata
fixedsmalltemperaturevalue(e.g., 0.1)remainsaviablesolutionandactsasstrongbaseline. We
ablatethisdesigninAppendixC.Wealsostudythelearnedsemanticsofpre-trainedmodelonnoisy
images(SeeAppendixE).
3.3 FINE-TUNING
Afterpre-training,theprojectorisdiscardedandwecombineE witharandomlyinitializeddecoder
θ
D andthenfine-tunethecompletemodelf end-to-endundereitherdiffusionorconsistencymodel
θ θ
trainingconfigurations(seeFigure2b).
Diffusionmodel. Wefine-tunethecompletemodelwiththedenoisingobjectiveinequation1. We
alsoincorporatetime-dependentweightingfunctionandsamplenoiselevelsfollowingaLogNormal
distribution. Wechoosediffusionmodel,insteadofflowmatching(Liuetal.,2022;Lipmanetal.,
2023),asitworksseamlesslywithourpre-trainingmethod,whichbuildsonthetheoreticalfounda-
tionsofconsistencymodels(Songetal.,2023). Wearguethatourpre-trainingmodelalsosupports
flowmatchingindownstreamtaskasthetimeconditionandnoiseschedulesareproperlyaligned,
akintotherecenteffort(Lu&Song,2025).
Consistency model. In early experiments, we observe standard consistency training suffers from
slowconvergenceandsuboptimalgenerationqualityduetothesupervisingsignalsonlycomefrom
thecleandata.Toaddressthis,weempiricallyintroduceanauxiliarylossbetweenthemodeloutputs
f (x ,t )andtheircorrespondingcleanimagesx usedtogeneratethenoisyinputsx . Itcan
θ tn n 0 tn
beformallydepictedby
(cid:20) (cid:21)
argminE d (W (f (x ,t ),t ),W (x ,t )) . (9)
NT-Xent ϕ θ tn n n ϕ t0 0
θ
Here,W isafrozencopyofthepre-trainedencoderE (withoutprojectorlayerL )andwon’tbe
ϕ θ θ
updatedduringfine-tuning. Thisapproachprovidescomplementarysupervisionwhentrainingcon-
sistencymodelwhileincurringnegligiblecost,andhasasimilarspirittotheconcurrentworks(Sto-
icaetal.,2025;Wang&He,2025). Notethatwedonotuseanyexternalmodels. Instead,wetake
full advantage of our pre-trained weights. As a result, we train consistency models by combining
equation5andequation9.
Wedeferdetaileddiffusionandconsistencymodeltrainingsettings(e.g. weighting,timeproposal
distribution,parameterization,etc.) toAppendixB.2.
4 EXPERIMENT
Datasetandnetworkarchitecture. WeconductexperimentsonImageNet-1K(Dengetal.,2009)
dataset. Weusevisiontransformer(ViT)(Vaswanietal.,2017)asourbackbone,andutilize16×16
patchsizeonImageNet-256and32×32onImageNet-512. Themodelinputtokensincludealearn-
abletoken[CLS],timetoken,andimagetokens. Duringfine-tuning,weusesamenumberofblocks
in encoder and decoder. To further improve training efficiency in pixel space, we add residual
connections between encoder and decoder as in (Hoogeboom et al., 2023; Bao et al., 2023), and
additionallyincorporatetimeconditionintodecoderusingadaLN-Zero(Peebles&Xie,2023). We
deferournetworkconfigurationtotheAppendixB.3.
Training. Inmainresults(Table124),weuse1024batchsizeinbothpre-trainingandfine-tuning.
We pre-train our model for 600K steps (480 epochs). Besides, during fine-tuning, we train diffu-
sionmodelsfor1Msteps(800epochs),andtrainconsistencymodelsfor700Ksteps(560epochs).
We train models in FP16 mixed precision mode, and use similar hyper-parameter settings across
experiments within each training stage. More implementation details, including hyper-parameters
andcomputationalcost, aredeferredtoAppendixB.2. Wealsodisplaymorequalitativeresultsin
AppendixF.
6

PublishedasaconferencepaperatICLR2026
Table1:System-levelcomparisononImageNet-256withCFG.Forlatent-spacemodels,wedisplay
model parameters and sampling GFLOPs of both the VAE and the generative model. We report
GFLOPsofourEPGfollowingDiT.†:
bothmodelparametersandGFLOPsarecomposedoftwo
generativemodelsandoneclassifier. Textingray: methodthatrequiresexternalmodelsinaddition
toVAE. Lineinblue: adoptclass-balancedsampling.
| Model | FID↓ IS↑ | Precision↑Recall↑ | NFE↓ Epochs | #Params GFLOPs↓ |
| ----- | -------- | ----------------- | ----------- | --------------- |
ModelsinLatentSpace
LDM(Rombachetal.,2022) 3.60 247.7 0.87 0.48 250×2 167 55+400M 336+104
USPDiT-XL/2(Chuetal.,2025) 2.33 267.0 - - 250×2 240 84+675M 312+119
MaskDiT(Zhengetal.,2024) 2.28 276.6 0.80 0.61 79×2 1600 84+675M 312+119
250×2
DiT-XL/2(Peebles&Xie,2023) 2.27 278.2 0.83 0.57 1400 84+675M 312+119
SiT-XL/2(Maetal.,2024) 2.06 277.5 0.83 0.59 250×2 1400 84+675M 312+119
REPA(Yuetal.,2025) 1.42 305.7 0.80 0.65 434 800 84+675M 312+119
| RAE(Zhengetal.,2025) | 1.28 262.9 | -   | - 50×2 800 | 415+839M107+146 |
| -------------------- | ---------- | --- | ---------- | --------------- |
ModelsinPixelSpace
ADM†(Dhariwal&Nichol,2021)
|                          | 3.94 215.8 | 0.83 0.53 | 500 963     | 673M 761    |
| ------------------------ | ---------- | --------- | ----------- | ----------- |
| RIN(Jabrietal.,2023)     | 3.42 182.0 | -         | - 1000 480  | 410M 334    |
| SiD(Hoogeboometal.,2023) | 2.44 256.3 | -         | - 250×2 800 | 2.46B 555   |
| VDM++(Kingma&Gao,2023)   | 2.12 278.1 | -         | - 250×2     | - 2.46B 555 |
PixNerd-XL/16(Wangetal.,2025) 1.93 297.0 0.79 0.59 100×2 320 700M 134
PixelFlow(Chenetal.,2025c) 1.98 282.1 0.81 0.60 - - 677M 2909
| SiD2(Hoogeboometal.,2025) | 1.72 -     | -         | - -     | - - 137   |
| ------------------------- | ---------- | --------- | ------- | --------- |
| EPG-XL/16                 | 2.04 283.2 | 0.80 0.61 | 75 800  | 583M 128  |
| EPG-XXL/16                | 1.87 287.6 | 0.80 0.63 | 75 800  | 789M 176  |
| EPG-G/16                  | 1.70 297.8 | 0.80 0.63 | 75 1600 | 1391M 321 |
| JiT-H/16(Li&He,2025)      | 1.86 303.4 | 0.78 0.62 | 191 600 | 953M 182  |
| JiT-G/16(Li&He,2025)      | 1.82 292.6 | 0.79 0.62 | 191 600 | 2B 383    |
| EPG-XXL/16                | 1.81 294.6 | 0.80 0.61 | 75 600  | 789M 176  |
| EPG-G/16                  | 1.75 275.1 | 0.80 0.62 | 75 600  | 1391M 321 |
| EPG-G/16                  | 1.58 298.4 | 0.80 0.63 | 75 1600 | 1391M 321 |
Evaluation. For a fair comparison with existing works, we use evaluation suite provided by
ADM(Dhariwal&Nichol,2021).EvaluationmetricsincludeFreche´tImageDistance(FID)(Heusel
et al., 2017), sFID (Nash et al., 2021), Inception Score (IS) (Salimans et al., 2016), Precision and
Recall (Kynka¨a¨nniemi et al., 2019). We report generation results with 50K images sampled by
utilizingtheHeunODEsampler(Karrasetal.,2022)with32samplingstepsinTable3andaddi-
tionallywithclassifier-freeguidance(CFG)(Ho&Salimans,2022)inTable1and 2,whereweuse
interval-cfg (Kynka¨a¨nniemi et al., 2024) with the recommended guidance interval (0.19, 1.61]. In
ablation studies, we sample diffusion models using Euler deterministic sampler with 50 sampling
steps,andreportFIDofdiffusionmodelswith10Kimages. Forconsistencymodels,wereportFID
with50Kimagesproducedviaone-stepsamplingacrossallexperiments.
Pre-training cost comparison with VAE. On ImageNet-256, utilizing 8xH200, we compare our
pre-trainingcostwiththesd-vae-mse†,whichiswidelyadoptedinVAE-basedmethods. Itisorig-
inallytrainedfor840Kstepsintotalwithabatchsizeof192onlarge-scaleopen-sourceddatasets.
ToachieveourperformancereportedinTable1,2,and4,thepre-trainingtakes57hours,111hours,
and100hoursrespectively.Incontrast,ittakes160hourstotrainsd-vae-mse.Sinceourpre-training
costissmallerthantheVAEmodel,weonlyreportourfine-tuningcost(inepochs)whencomparing
withlatent-spacemethods. WebenchmarkoveralltrainingefficiencyagainstDiTonImageNet-256
inTable5.
†https://huggingface.co/stabilityai/sd-vae-ft-mse
7

PublishedasaconferencepaperatICLR2026
Table2: System-levelcomparisononImageNet-512withCFG.SettingsarethesameasTable1.
| Model |     | FID↓ IS↑ | Precision↑Recall↑ | NFE↓ Epochs | #Params | GFLOPs↓ |
| ----- | --- | -------- | ----------------- | ----------- | ------- | ------- |
ModelsinLatentSpace
U-ViT-H/4(Baoetal.,2023) 4.05 263.8 0.84 0.48 50×2 400 84M+501M1260+133.0
DiT-XL/2(Peebles&Xie,2023) 3.04 240.8 0.84 0.54 250×2 600 84M+675M1260+524.6
SiT-XL/2(Maetal.,2024) 2.62 252.2 0.84 0.57 250×2 600 84M+675M1260+524.6
MaskDiT(Zhengetal.,2024) 2.50 256.7 0.83 0.56 79×2 800 84M+675M1260+524.6
ModelsinPixelSpace
| RIN(Jabrietal.,2023) |     | 3.95 216.0 | -   | - 1000 | 800 320M | 415 |
| -------------------- | --- | ---------- | --- | ------ | -------- | --- |
ADM(Dhariwal&Nichol,2021) 3.85 221.7 0.84 0.53 500 1081 731M 2813
| SiD(Hoogeboometal.,2023) |     | 3.02 248.7 | -   | - 250×2 | 800 2.46B | -   |
| ------------------------ | --- | ---------- | --- | ------- | --------- | --- |
PixelNerd(Wangetal.,2025) 2.84 245.6 0.80 0.59 100×2 320 700M 583
250×2
| VDM++(Kingma&Gao,2023) |     | 2.65 278.1 | -         | -   | 800 2.46B | -   |
| ---------------------- | --- | ---------- | --------- | --- | --------- | --- |
| EPG-L/32               |     | 2.43 289.7 | 0.82 0.57 | 75  | 600 540M  | 113 |
| EPG-L/32               |     | 2.35 295.4 | 0.82 0.57 | 75  | 800 540M  | 113 |
Table 3: Class-conditional generation per- Table 4: Benchmarking few-step class-conditional
| formancecomparingwithDiTandSiT. |     |     | imagegenerationonImageNet-256. |     |     |     |
| ------------------------------- | --- | --- | ------------------------------ | --- | --- | --- |
Model FID↓ sFID↓ IS↑ Epochs #Params Model FID↓NFE↓Epochs #Params
| DiT-B/2 43.5 | - - | 80 84M+130M |     |     |     |     |
| ------------ | --- | ----------- | --- | --- | --- | --- |
ModelsinLatentSpace
| SiT-B/2 33.0  | 6.46 43.71 | 80 84M+130M |                          |     |         |            |
| ------------- | ---------- | ----------- | ------------------------ | --- | ------- | ---------- |
|               |            |             | iCT-XL/2(Songetal.,2023) |     | 34.24 1 | - 84M+675M |
| EPG-B/16 52.0 | 8.25 24.34 | 80 229M     |                          |     |         |            |
|               |            |             |                          |     | 20.30 2 | - 84M+675M |
| EPG-B/16 31.9 | 6.80 42.70 | 160 229M    |                          |     |         |            |
EPG-B/16 25.1 6.27 54.25 240 229M Shortcut-XL/2(Fransetal.,2025)10.60 1 250 84M+675M
|                |                 |               |                     |     | 7.80 4 | 250 84M+675M  |
| -------------- | --------------- | ------------- | ------------------- | --- | ------ | ------------- |
| DiT-XL/2 19.5  | - -             | 80 84M+675M   |                     |     |        |               |
|                |                 |               | IMM(Zhouetal.,2025) |     | 8.05 1 | 6395 84M+675M |
| SiT-XL/2 17.2  | - -             | 80 84M+675M   |                     |     |        |               |
| EPG-XL/16 15.9 | 6.28 72.43      | 80 583M       | ModelsinPixelSpace  |     |        |               |
| DiT-XL/2       | 9.6 6.85 121.50 | 1400 84M+675M |                     |     |        |               |
|                |                 |               | EPG-L/16            |     | 8.82 1 | 560 540M      |
| SiT-XL/2       | 8.3 6.32 131.70 | 1400 84M+675M |                     |     |        |               |
| EPG-XL/16      | 6.6 5.16 141.09 | 800 583M      |                     |     |        |               |
4.1 MAINRESULTS
DiffusionModel. InTable1,whencomparedtodiffusionmodelstrainedinthelatentspace,EPG-
XXL/16surpassesoneoftheleadingmodelsSiT-XL/2withsimilaroverallmodelparameters,e.g.,
789M v.s. 759M, and approximately 50% of its training cost. We display the FID convergence
of EPG-XL/16 in Figure 7. Our EPG models are in parallel to methods like REPA and RAE and
canalsobenefitfromincorporatingexternalsupervision,whichweleavetoourfuturework. When
comparingwithpixel-spacediffusionmodels,EPGachievesthebestFIDwhilebridgingtheperfor-
manceandefficiencygapwithVAE-basedcounterparts. OurEPGmodelsalsodemonstratestrong
scalability with respect to model sizes. By further increasing model parameters to 1391M, our
EPG-G/16 model achieves 1.58 FID with class-balanced sampling, outperforming JiT-G/16 by a
largemargin. Weattributethistothestrongsemanticqualityandconsistencyfromthepre-trained
weights. Our performance advantage over JiT also reveals that training diffusion model with the
original pixel-wise prediction loss alone is inefficient in capturing rich semantics thus leading to
severeoverfitting(Li&He,2025)andpoorscalability. Wecompareclass-conditionalimagegener-
ationperformancewithSiTandDiTofdifferentsizesinTable3.
EPG’s performance on ImageNet-512 (Table 2) confirms its ability to scale efficiently to high-
resolution generation. With large 32×32 patch size, it delivers strong generation quality with sig-
nificantlylowcomputationaloverhead(GFLOPs),allwithoutrelyingonexternalVAEs. Theresults
onImageNetpositionEPGasascalableandefficientsolutionforpixel-spacegeneration.
ConsistencyModel. Tothebestofourknowledge,wearethefirsttosuccessfullytrainconsistency
model without relying on pre-trained VAEs or diffusion models. As shown in Table 4, EPG-L/16
reaches 8.82 FID with one step generation, substantially outperforming iCT-XL/2, its latent-space
8

PublishedasaconferencepaperatICLR2026
Table5: TrainingefficiencycomparisonwithDiTwith Table 6: Comparing FID scores with
8×H200GPU.†:
|              | measuredwithofficialcodes. | baselinemethodsindownstreamtasks. |             |             |
| ------------ | -------------------------- | --------------------------------- | ----------- | ----------- |
| Model        | FID Cost(hours)            | #Params                           | Experiment  | DM CM       |
| sd-vae-mse†  |                            |                                   | REPASiT-B   | 72.71 -     |
|              | - 160                      | 84M                               |             |             |
|              |                            |                                   | MoCov3ViT-B | 56.26 36.77 |
| OurPre-train | - 57                       | 106M                              |             |             |
|              |                            |                                   | Scratch     | 59.69 NaN   |
| DiT-XL/2†    | 2.27 506                   | 675M                              | rRCM        | 46.51 37.55 |
| EPG-XL/16    | 2.04 139                   | 583M                              | EPG-B/16    | 41.36 33.12 |
| EPG-XXL/16   | 1.87 160                   | 789M                              |             |             |
Figure 3: Performance in downstream tasks scales with pre-training compute budget. DM, CM:
fine-tuneunderthesettingsofdiffusionorconsistencymodel.
counterpart. Besides, EPG-L/16 outperforms Shortcut-XL/2 in one-step generation, while leaving
asmallperformancegaptoits4-stepgenerationresult. Noticeably,IMMmarginallysurpassesour
model by 0.77 FID but requires 11× more training compute, highlighting practical advantages of
ourmethod. WedisplaytheFIDconvergenceofEPG-L/16inFigure7.
4.2 ABLATIONSTUDY
Comparing with pixel-space baselines. On ImageNet-224, we compare with several pixel-space
baselines in training diffusion and consistency model. (1) REPA (Yu et al., 2025), (2) load pre-
trainedMoCov3(Chenetal.,2021)weights,(3)trainfromscratch,and(4)pre-trainwithoriginal
rRCMframework(Leietal.,2025). WedisplayFIDresultsinTable6. Themodelequippedwith
REPA yields the worst generation quality. Besides, The model loaded with pre-trained MoCo v3
weightsdemonstratebetterresultsandtrainingstabilitythantheonetrainedfromscratch. Incom-
parisonwiththemodelpre-trainedbyrRCM,ourEPGdemonstratesconsistentlybettergeneration
performance in both diffusion and consistency training tasks, indicating the remarkable effective-
nessofourimprovements. Notably,ourframeworkismuchconciseanddoesnotintroducecoupled
hyper-parameters. WedeferimplementationdetailsofthebaselinemethodstoAppendixB.1.
Scalability. We study the scalability of our method on pre-training batch size and model parame-
ters with results shown in Figure 3. Specifically, we compare downstream model performance by
increasing the pre-training batch size from 256 to 1024 (first two columns). In addition, we study
theimpactofthemodelparametersbyscalingtheencoderfrom64Mto107Mand225M(lasttwo
columns). The decoder is scaled accordingly during fine-tuning, resulting in complete models of
116M, 229M, and 540M parameters, respectively. As demonstrated, the generation performance
on downstream tasks improves as the pre-training budget increases. This scalability positions our
framework as a promising solution for high-resolution and multi-modal image generation, where
trainingandsamplingefficiencyarecritical.
| 5 RELATED | WORK |     |     |     |
| --------- | ---- | --- | --- | --- |
Trainingdiffusionmodelinpixel-spaceTrainingdiffusionmodelsdirectlyinpixelspaceisnoto-
riouslychallengingduetohighcomputationalcostsandslowconvergenceonhigh-resolutiondata.
Prior work addresses this through optimizing model architectures (Jabri et al., 2023), improving
diffusionformulations(Hoogeboometal.,2023;Kingma&Gao,2023),anddecomposedtraining
stages with masked pre-training (Lei et al., 2023) or cascaded diffusion models (Ho et al., 2021).
Whiletheseeffortsenhancegenerationqualityofpixel-spacediffusion,theystilllagbehindlatent-
9

PublishedasaconferencepaperatICLR2026
space methods in both performance and efficiency. Our work bridges this gap, establishing a new
state-of-the-art for pixel-space approaches utilizing similar training cost as latent-space baselines
yetwithfewersamplingsteps.
Acceleratediffusionmodeltraining. Ononehand,currentworksindiffusionmodelsarefocusing
onacceleratingtrainingspeedbyincorporatingadditionalrepresentationalsupervision.However,as
farasweknow,alltheseeffortsremainconfinedinthelatent-spacetrainingformulation. Yuetal.
(2025)alignsintermediatefeaturesofdiffusionmodelswiththosefromoff-the-shelfSSLmodels.
Asfollowupworks,severalvariants(Lengetal.,2025;Yaoetal.,2025)havebeenproposed.Leng
et al. (2025) train both VAE and diffusion models in an end-to-end manner, achieving superior
trainingefficiencyyetitstillreliesontrainedVAEs. Incontrast,anotherlineofworks(Chuetal.,
2025;Stoicaetal.,2025;Wang&He,2025)speedupmodeltrainingbyincorporatingrepresentation
learningloss,withoutrelyingonexternalSSLmodels. ThemostrelatedworktooursisUSP(Chu
et al., 2025), which contains a strong representation learning stage to accelerate the training of
diffusion models. In contrast, our study focuses on the image space instead of latent space. In
addition, Stoica et al. (2025) and Wang & He (2025) accelerate model training by incorporating
contrastiveloss,imposedeitheronpredictedcleanimagesorintermediatefeatures.
Few-stepgenerativemodels. Consistencymodels (Song&Dhariwal,2023;Songetal.,2023;Lu
&Song,2025)enablesingle-stepsamplingbyenforcingconsistencyacrossdeterministicdiffusion
trajectories. While theoretically appealing, CMs face amplified training challenges due to sparse
supervisionatnarrownoiseintervals. Solutionslikeweightinitializationfrompretraineddiffusion
models (Geng et al., 2025) mitigate this but remain infeasible without access to trained diffusion
models. Meanwhile, Shortcut model (Frans et al., 2025) and IMM (Zhou et al., 2025) provide
insightfulsolutionsforachievingfew-stepgenerationwithsolidtheoreticalinnovations. Incontrast,
from an empirical perspective, we offer an effective solution for training one-shot generators on
high-resolutionimagesdirectlyinpixelspace.
6 DISCUSSION
Conclusion.Wepresentatwo-stagetrainingframeworkfortrainingdiffusionandconsistencymod-
elsinpixelspace. Itsuccessfullybridgestheperformanceandefficiencygapbetweenpixel-space
trainings and the latent-space approaches, reaching SOTA performance on ImageNet dataset. By
identifyingthesemanticrolesofencoderanddecoderindiffusion-basedgenerativemodels,wepro-
vide a practical pathway for efficiently training the generative models. We hope it will motivate
futureeffortstoimprovegenerationqualitywithwell-establishedinsightsfromthetraditionalvisual
domain.
AdvantagesoverVAE-basedmethods/LDMframework. Ourtwo-stagetrainingframeworkfun-
damentallychallengesthedominantLDMparadigm. Itavoidsthetrainingcomplexityandperfor-
mance bottleneck rooted in the VAE-based LDM framework, lowering the barrier to adapt gener-
ative models to new and unseen data. Besides, the pre-training is significantly efficient than VAE
andthepre-trainedmodelcouldimmediatelybenefitthedownstreamgenerativemodeltraining(see
Figure 7). As reported in Table 5, our diffusion model surpasses DiT in both performance and
efficiency by a large margin. Moreover, by increasing model patch size proportionally to image
resolutions(e.g. 16x16onImageNet-256and32x32onImageNet-512),ourmethodbenefitsfrom
significanttrainingefficiencyacrossresolutionsintermsofbothGFLOPsandtrainingtime.
Limitations. OurEPGscurrentlyunder-performleadinglatent-spacemethodslikeREPAandRAE.
However, theperformancegapcanbelargelyexplainedbyasignificantdisparityintrainingcom-
pute.OurexperimentsinTable1supportthis,showingthattheperformanceislimitedbytheoverall
trainingbudget,notbyafundamentallimitationofourapproach. Thisfindingpositionsourmethod
as a highly scalable and promising approach for training pixel-space diffusion-based generative
models. Anaturalnextstep, whichweleaveforfuturework, istoleveragepowerfuloff-the-shelf
backbonestoacceleratethisscalingandfurtherclosetheperformancegap.
10

PublishedasaconferencepaperatICLR2026
REFERENCES
Fan Bao, Shen Nie, Kaiwen Xue, Yue Cao, Chongxuan Li, Hang Su, and Jun Zhu. All are worth
words:Avitbackbonefordiffusionmodels,2023.URLhttps://arxiv.org/abs/2209.
12152.
Nicholas M. Boffi, Michael S. Albergo, and Eric Vanden-Eijnden. How to build a consistency
model: Learning flow maps via self-distillation, 2025. URL https://arxiv.org/abs/
2505.18825.
Mathilde Caron, Hugo Touvron, Ishan Misra, Herve´ Je´gou, Julien Mairal, Piotr Bojanowski, and
ArmandJoulin. Emergingpropertiesinself-supervisedvisiontransformers,2021. URLhttps:
//arxiv.org/abs/2104.14294.
Chubin Chen, Sujie Hu, Jiashu Zhu, Meiqi Wu, Jintao Chen, Yanxun Li, Nisha Huang, Chengyu
Fang,JiahongWu,XiangxiangChu,etal. Tamingpreferencemodecollapseviadirectionalde-
couplingalignmentindiffusionreinforcementlearning.arXivpreprintarXiv:2512.24146,2025a.
ChubinChen,JiashuZhu,XiaokunFeng,etal. S2-guidance: Stochasticselfguidancefortraining-
freeenhancementofdiffusionmodels. arXivpreprintarXiv:2508.12880,2025b.
Shoufa Chen, Chongjian Ge, Shilong Zhang, Peize Sun, and Ping Luo. Pixelflow: Pixel-space
generativemodelswithflow,2025c. URLhttps://arxiv.org/abs/2504.07963.
Ting Chen, Simon Kornblith, Mohammad Norouzi, and Geoffrey Hinton. A simple framework
for contrastive learning of visual representations, 2020. URL https://arxiv.org/abs/
2002.05709.
Xinlei Chen and Kaiming He. Exploring simple siamese representation learning, 2020. URL
https://arxiv.org/abs/2011.10566.
Xinlei Chen, SainingXie, andKaiming He. Anempirical studyof trainingself-supervised vision
transformers. InProceedingsoftheIEEE/CVFinternationalconferenceoncomputervision,pp.
9640–9649,2021.
Xiangxiang Chu, Renda Li, and Yong Wang. Usp: Unified self-supervised pretraining for image
generationandunderstanding. arXivpreprintarXiv:2503.06132,2025.
JiaDeng,WeiDong,RichardSocher,Li-JiaLi,KaiLi,andLiFei-Fei. Imagenet: Alarge-scalehi-
erarchicalimagedatabase. In2009IEEEconferenceoncomputervisionandpatternrecognition,
pp.248–255.Ieee,2009.
Prafulla Dhariwal and Alex Nichol. Diffusion models beat gans on image synthesis, 2021. URL
https://arxiv.org/abs/2105.05233.
Kevin Frans, Danijar Hafner, Sergey Levine, and Pieter Abbeel. One step diffusion via shortcut
models. In The Thirteenth International Conference on Learning Representations, 2025. URL
https://openreview.net/forum?id=OlzB6LnXcS.
ZhengyangGeng,AshwiniPokle,WeijianLuo,JustinLin,andJZicoKolter. Consistencymodels
madeeasy. InTheThirteenthInternationalConferenceonLearningRepresentations,2025. URL
https://openreview.net/forum?id=xQVxo9dSID.
Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dolla´r, and Ross Girshick. Masked
autoencoders are scalable vision learners, 2021. URL https://arxiv.org/abs/2111.
06377.
Martin Heusel, Hubert Ramsauer, Thomas Unterthiner, Bernhard Nessler, and Sepp Hochre-
iter. Gans trained by a two time-scale update rule converge to a local nash equilibrium.
In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and
R. Garnett (eds.), Advances in Neural Information Processing Systems, volume 30. Curran
Associates, Inc., 2017. URL https://proceedings.neurips.cc/paper_files/
paper/2017/file/8a1d694707eb0fefe65871369074926d-Paper.pdf.
11

PublishedasaconferencepaperatICLR2026
JonathanHoandTimSalimans.Classifier-freediffusionguidance,2022.URLhttps://arxiv.
org/abs/2207.12598.
JonathanHo,AjayJain,andPieterAbbeel. Denoisingdiffusionprobabilisticmodels,2020. URL
https://arxiv.org/abs/2006.11239.
Jonathan Ho, Chitwan Saharia, William Chan, David J. Fleet, Mohammad Norouzi, and Tim Sal-
imans. Cascaded diffusion models for high fidelity image generation, 2021. URL https:
//arxiv.org/abs/2106.15282.
EmielHoogeboom,JonathanHeek,andTimSalimans. Simplediffusion: End-to-enddiffusionfor
highresolutionimages,2023. URLhttps://arxiv.org/abs/2301.11093.
Emiel Hoogeboom, Thomas Mensink, Jonathan Heek, Kay Lamerigts, Ruiqi Gao, and Tim Sali-
mans. Simplerdiffusion(sid2): 1.5fidonimagenet512withpixel-spacediffusion, 2025. URL
https://arxiv.org/abs/2410.19324.
Allan Jabri, David Fleet, and Ting Chen. Scalable adaptive computation for iterative generation,
2023. URLhttps://arxiv.org/abs/2212.11972.
TeroKarras,MiikaAittala,TimoAila,andSamuliLaine. Elucidatingthedesignspaceofdiffusion-
basedgenerativemodels. Advancesinneuralinformationprocessingsystems,35:26565–26577,
2022.
DiederikKingmaandRuiqiGao. Understandingdiffusionobjectivesastheelbowithsimpledata
augmentation. AdvancesinNeuralInformationProcessingSystems,36:65484–65516,2023.
Diederik P Kingma and Max Welling. Auto-encoding variational bayes, 2013. URL https:
//arxiv.org/abs/1312.6114.
TuomasKynka¨a¨nniemi,MiikaAittala,TeroKarras,SamuliLaine,TimoAila,andJaakkoLehtinen.
Applying guidance in a limited interval improves sample and distribution quality in diffusion
models. AdvancesinNeuralInformationProcessingSystems,37:122458–122483,2024.
Tuomas Kynka¨a¨nniemi, Tero Karras, Samuli Laine, Jaakko Lehtinen, and Timo Aila. Improved
precision and recall metric for assessing generative models, 2019. URL https://arxiv.
org/abs/1904.06991.
Jiachen Lei, Qinglong Wang, Peng Cheng, Zhongjie Ba, Zhan Qin, Zhibo Wang, Zhenguang
Liu, and Kui Ren. Masked diffusion models are fast distribution learners. arXiv preprint
arXiv:2306.11363,2023.
Jiachen Lei, Julius Berner, Jiongxiao Wang, Zhongzhu Chen, Chaowei Xiao, Zhongjie Ba, Kui
Ren,JunZhu,andAnimaAnandkumar. Robustrepresentationconsistencymodelviacontrastive
denoising. InTheThirteenthInternationalConferenceonLearningRepresentations,2025. URL
https://openreview.net/forum?id=armbJRJdrH.
Xingjian Leng, Jaskirat Singh, Yunzhong Hou, Zhenchang Xing, Saining Xie, and Liang Zheng.
Repa-e: Unlocking vae for end-to-end tuning with latent diffusion transformers, 2025. URL
https://arxiv.org/abs/2504.10483.
TianhongLiandKaimingHe. Backtobasics:Letdenoisinggenerativemodelsdenoise,2025. URL
https://arxiv.org/abs/2511.13720.
TianhongLi,DinaKatabi,andKaimingHe. Returnofunconditionalgeneration: Aself-supervised
representationgenerationmethod,2024. URLhttps://arxiv.org/abs/2312.03701.
YaronLipman,RickyT.Q.Chen,HeliBen-Hamu,MaximilianNickel,andMattLe.Flowmatching
forgenerativemodeling,2023. URLhttps://arxiv.org/abs/2210.02747.
Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and
transferdatawithrectifiedflow. arXivpreprintarXiv:2209.03003,2022.
ChengLuandYangSong.Simplifying,stabilizingandscalingcontinuous-timeconsistencymodels,
2025. URLhttps://arxiv.org/abs/2410.11081.
12

PublishedasaconferencepaperatICLR2026
Nanye Ma, Mark Goldstein, Michael S. Albergo, Nicholas M. Boffi, Eric Vanden-Eijnden, and
SainingXie. Sit: Exploringflowanddiffusion-basedgenerativemodelswithscalableinterpolant
transformers,2024. URLhttps://arxiv.org/abs/2401.08740.
Charlie Nash, Jacob Menick, Sander Dieleman, and Peter W Battaglia. Generating images with
sparserepresentations. arXivpreprintarXiv:2103.03841,2021.
WilliamPeeblesandSainingXie.Scalablediffusionmodelswithtransformers,2023.URLhttps:
//arxiv.org/abs/2212.09748.
Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Bjo¨rn Ommer. High-
resolutionimagesynthesiswithlatentdiffusionmodels, 2022. URLhttps://arxiv.org/
abs/2112.10752.
Tim Salimans, Ian Goodfellow, Wojciech Zaremba, Vicki Cheung, Alec Radford, and Xi Chen.
Improvedtechniquesfortraininggans. Advancesinneuralinformationprocessingsystems, 29,
2016.
Yang Song and Prafulla Dhariwal. Improved techniques for training consistency models. arXiv
preprintarXiv:2310.14189,2023.
YangSong,JaschaSohl-Dickstein,DiederikP.Kingma,AbhishekKumar,StefanoErmon,andBen
Poole. Score-based generative modeling through stochastic differential equations, 2021. URL
https://arxiv.org/abs/2011.13456.
Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya Sutskever. Consistency models, 2023. URL
https://arxiv.org/abs/2303.01469.
George Stoica, Vivek Ramanujan, Xiang Fan, Ali Farhadi, Ranjay Krishna, and Judy Hoffman.
Contrastiveflowmatching. arXivpreprintarXiv:2506.05350,2025.
Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez,
Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural informa-
tionprocessingsystems,30,2017.
RunqianWangandKaimingHe. Diffuseanddisperse: Imagegenerationwithrepresentationregu-
larization. arXivpreprintarXiv:2506.09027,2025.
ShuaiWang,ZitengGao,ChenhuiZhu,WeilinHuang,andLiminWang. Pixnerd:Pixelneuralfield
diffusion,2025. URLhttps://arxiv.org/abs/2507.23268.
JingfengYao,BinYang,andXinggangWang. Reconstructionvs.generation: Tamingoptimization
dilemmainlatentdiffusionmodels,2025. URLhttps://arxiv.org/abs/2501.01423.
Sihyun Yu, Sangkyung Kwak, Huiwon Jang, Jongheon Jeong, Jonathan Huang, Jinwoo Shin, and
SainingXie. Representationalignmentforgeneration: Trainingdiffusiontransformersiseasier
thanyouthink,2025. URLhttps://arxiv.org/abs/2410.06940.
BoyangZheng,NanyeMa,ShengbangTong,andSainingXie. Diffusiontransformerswithrepre-
sentationautoencoders,2025. URLhttps://arxiv.org/abs/2510.11690.
HongkaiZheng,WeiliNie,ArashVahdat,andAnimaAnandkumar.Fasttrainingofdiffusionmodels
withmaskedtransformers. InTransactionsonMachineLearningResearch(TMLR),2024.
Linqi Zhou, Stefano Ermon, and Jiaming Song. Inductive moment matching. In Forty-second
International Conference on Machine Learning, 2025. URL https://openreview.net/
forum?id=pwNSUo7yUb.
13

PublishedasaconferencepaperatICLR2026
| A THE | USE | LARGE | LANGUAGE | MODELS | (LLMS) |     |     |     |     |
| ----- | --- | ----- | -------- | ------ | ------ | --- | --- | --- | --- |
OF
Toenhancetheclarityandreadabilityofthiswork,weutilizedDeepSeek‡
forlanguagerefinement
inseveralsections(e.g., abstractandintroduction)ofthemanuscript. Thetool’ssuggestionswere
reviewedandeditedtoensuretechnicalaccuracyandalignmentwiththepaper’sscientificcontent.
| B IMPLEMENTATION |     |     | DETAILS |     |     |     |     |     |     |
| ---------------- | --- | --- | ------- | --- | --- | --- | --- | --- | --- |
B.1 BASELINEMETHODS
WeintroducetheimplementationdetailsforbaselinemethodslistedinTable6.
MoCov3. Utilizingpre-trainedMoCov3ViT-Bmodel(pre-trainedfor300epochs),weattachan
additional decoder comprising 12 ViT layers and fine-tune the complete model end-to-end. Note
thatwealsoaddresidualconnectionsbetweentheencoderanddecoder,anduseadaLN-Zerointhe
decoder. SimilartoourBase/16model,thecompletemodelcontains229Mparameters. Toenable
class-conditionaldenoisingtraining,weprependanextrazeroembeddingtotheencoder’soriginal
positional embedding. Besides, we concatenate the class and timestep embeddings with the noisy
imagetokensandfeedthemasinputtokenstothemodel.
REPAinpixelspace. WeusetheofficialimplementationandtrainSiT-L/16withthedefaulthyper-
parametersettings.
rRCM. We use the official checkpoint of pre-trained rRCM encoder. It has the same structure as
ourBasemodelwhilebeingpre-trainedwith4096batchsizefor600ksteps.
|     |     |     |     | Table | 7: Network | configurations |     | of EPG. | Encoder |
| --- | --- | --- | --- | ----- | ---------- | -------------- | --- | ------- | ------- |
𝒙 !"
anddecodersettingsareseparatedbycomma.
|            |     | ViTBlock |     |     | Model | Blocks      | Dim | Heads Params |     |
| ---------- | --- | -------- | --- | --- | ----- | ----------- | --- | ------------ | --- |
| AdaLN-Zero |     |          | …   |     | Small | 6,6 768,768 |     | 12,12 116M   |     |
×𝑳
|       |     |          |     |     | Base  | 12,12 768,768   |     | 12,12 229M  |     |
| ----- | --- | -------- | --- | --- | ----- | --------------- | --- | ----------- | --- |
| 𝑡 + 𝑦 |     | ViTBlock |     |     | Large | 16,16 1024,1024 |     | 16,16 540M  |     |
|       |     |          |     |     | XL    | 12,12 768,1584  |     | 12,22 583M  |     |
|       |     |          |     |     | XXL   | 12,12 768,1920  |     | 12,16 789M  |     |
|       |     |          |     |     | G     | 12,12 768,2688  |     | 12,21 1391M |     |
ViTBlock
|     |     |     | … ×𝑳 | Table         | 8: Network | configurations |                | of encoder  | in  |
| --- | --- | --- | ---- | ------------- | ---------- | -------------- | -------------- | ----------- | --- |
|     |     |     |      | pre-training, | named      | as             | Representation | Consistency |     |
ViTBlock
Model(RCM)forclarity.
|     | 𝑐+𝑦 |     | 𝑡 𝒙 !! |     | Model | Blocks | Dim Heads | Params |     |
| --- | --- | --- | ------ | --- | ----- | ------ | --------- | ------ | --- |
|     |     |     |        |     | RCM-S | 6      | 768 12    | 64M    |     |
Figure4: ThenetworkarchitectureofEPGutilizedin
|                            |     |     |     |     | RCM-B | 12  | 768 12  | 106M |     |
| -------------------------- | --- | --- | --- | --- | ----- | --- | ------- | ---- | --- |
| downstreamgenerativetasks. |     |     |     |     | RCM-L | 16  | 1024 16 | 225M |     |
B.2 IMPLEMENTATIONDETAILS
Datapre-processing. Wepre-processImageNetdatasetbycenter-croppingimagesinto256×256
or512×512andsaveimagesinlosslessPNGformat.
Training settings. We adopt the definition of SDEs and the time discretization strategy from
EDM(Karrasetal.,2022),aswediscussedinSection2. ThetimehorizonisdividedintoN non-
overlapping intervals, where each interval endpoint n is mapped to discretized time step (or noise
level)viathefollowingequation
|     |          |     | n (σ1/ρ |            |      |        |      |     |      |
| --- | -------- | --- | ------- | ---------- | ---- | ------ | ---- | --- | ---- |
|     | t =(σ1/ρ |     | +       | −σ1/ρ ))ρ, | with | n∈[0,N | −1]. |     | (10) |
|     | n        | max | N −1    | min max    |      |        |      |     |      |
‡https://www.deepseek.com
14

PublishedasaconferencepaperatICLR2026
Table9: Ourpre-trainingandfine-tuningdiffusionsettings. †: Indenoisingtraining,wefirstsampletfrom
acontinuouslognormaldistributionandthenmapittothenearestdiscretevaluet . ‡: thedenoiserpredicts
n
cleanimagexatdifferentnoiselevels.
|                           |     | Pre-training |     | DenoisingTraining |      |     | ConsistencyTraining |     |
| ------------------------- | --- | ------------ | --- | ----------------- | ---- | --- | ------------------- | --- |
| TotaldiscretizationstepsN |     | from20to1280 |     |                   | 1280 |     | ∞(Continuous)       |     |
Norp(r/t) followiCT(Song&Dhariwal,2023) Constant followECT(Gengetal.,2025)
| Weightingλ(t)   |     |           | 1.0   |     | 1         |     |     | 1         |
| --------------- | --- | --------- | ----- | --- | --------- | --- | --- | --------- |
|                 |     |           |       |     | tn−tn−1   |     |     | t−r       |
|                 |     | (cid:113) |       |     | (cid:113) |     |     | (cid:113) |
| Preconditioning |     | 1/ t2     | n +σ2 | 1/  | t2 n +σ2  |     | 1/  | t2+σ2     |
|                 |     |           | data  |     | data      |     |     | data      |
Timecondition c(t)=1000∗ 1lnt c(t)=1000∗ 1lnt c(t)=1000∗ 1lnt
|     |     |     | 4   |     | 4   |     |     | 4   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
NoiseSampling n∼U(0,N) tn∼lognormal(−1.2,1.6)†t∼lognormal(−0.4,1.6),r∼p(r|t)
| Trainingobjective |     | Equation8 |     |     | Equation1 |     | Equation5+Equation9 |     |
| ----------------- | --- | --------- | --- | --- | --------- | --- | ------------------- | --- |
x-prediction‡
| Modelparameterization |     |              | -   |              |     |     |              | Equation4 |
| --------------------- | --- | ------------ | --- | ------------ | --- | --- | ------------ | --------- |
| Shiftingofnoiselevel  |     | imagesize/64 |     | imagesize/64 |     |     | imagesize/64 |           |
(Hoogeboometal.,2023)
Here,σ max = 80,σ min = 0.002,ρ = 7,N istotaldiscretizationstep. Toregularizemodelinput,
x
| wealsoemploythepreconditioning |     |     | t fromEDMwithσ |     |     | =0.5. |     |     |
| ------------------------------ | --- | --- | -------------- | --- | --- | ----- | --- | --- |
|                                |     |     | σda ta +t2     |     |     | data  |     |     |
We consider our pre-training as a combination of representation learning and consistency train-
ing(Song&Dhariwal,2023).Therefore,hyper-parametersforrepresentationlearningaregrounded
inSSLbestpractices: weuseMoCov3’saugmentationstrategies(Chenetal.,2021)forcontrastive
losscomputation,settheEMAcoefficientto0.99forthemomentumencoderE ,andadoptalin-
θ−
earlearningrateschedulescaledtobatchsize(6e-4for1024batchsize). WeuseAdamWoptimizer
withdefaultbetavalues. Builtontopofthese,wedeterminehyper-parametersoftherepresentation
consistencylossinequation8. Inspecific,weadoptthetimediscretizationannealingschedulefrom
iCT(Song&Dhariwal,2023),andimplementatemperatureschedulelinearlyinterpolatedbetween
| τ =0.1andτ =0.2. | SeeSectionCforablationonthisdesign. |     |     |     |     |     |     |     |
| ---------------- | ----------------------------------- | --- | --- | --- | --- | --- | --- | --- |
| 1 2              |                                     |     |     |     |     |     |     |     |
After pre-training, we fine-tune model under diffusion/consistency model training configurations.
Weutilizex-predictionfordiffusionmodelandtheEDMformulation(Equation4)forconsistency
model.Wealsoscalethenoiselevelaccordingtoimage sizeoftrainingdata.Detailedpre-training
and fine-tuning hyper-parameters are displayed in Table 10 and 11. For clarity, following (Lei
et al., 2025), we name the pre-trained model as Representation Consistency Model (RCM) in our
| discussionsbelow. | WedisplaytheRCMmodelconfigurationsinTable8. |     |     |     |     |     |     |     |
| ----------------- | ------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
B.3 NETWORKCONFIGURATION.
We list our model configurations in Table 7, and network structure in Figure 4. We use the Small
andBasemodelinourablationstudies.
B.4 COMPUTATIONALCOST
Utilizing8×H200GPUs,thepre-trainingtakes57hoursforRCM-B/16,100hoursforRCM-L/16
onImageNet-256,and111hoursforRCM-L/32onImageNet-512. Forthedenoisingtask,training
onImageNet-256takes139hoursforEPG-XL/16,160hoursforEPG-XXL/16,and267hoursfor
EPG-G/16(on16×H200GPUs). OnImageNet-512,trainingtheEPG-L/32modeltakes100hours.
TheEPG-L/16consistencytrainingonImageNet-256takes156hours.
| C ADDITIONAL | ABLATION |     | STUDY |     |     |     |     |     |
| ------------ | -------- | --- | ----- | --- | --- | --- | --- | --- |
Inthissection,weconductablationstudiesonthetemperaturevalueandtrainingobjectivesofpre-
training, andauxiliarylossinconsistencyfine-tuning. Besides, givenpre-trainedencoder, wealso
studyhowtheflexibilityofupdatingitsparametersimpactsdownstreamperformancebycontrolling
its learning rate. By default, We experiment with EPG-B/16 and pre-train the encoder for 300K
steps. Subsequently, we fine-tune downstream diffusion models for 100K steps with 1024 batch
size,andconsistencymodelsfor200Kstepswith256batchsize.
15

PublishedasaconferencepaperatICLR2026
Table10:Hyper-parametersusedinPre-training.
|     |     |     |     |               |     | RCM-S,RCM-B |                  | RCM-L |      |     |
| --- | --- | --- | --- | ------------- | --- | ----------- | ---------------- | ----- | ---- | --- |
|     |     |     |     | Bs            |     |             |                  | 1024  |      |     |
|     |     |     |     | Trainingsteps |     |             |                  | 600k  |      |     |
|     |     |     |     | Lr            |     |             | 6e-4,CosineDecay |       |      |     |
|     |     |     |     | Optimizer     |     |             | AdamW(0.9,0.999) |       |      |     |
|     |     |     |     | Wd            |     |             | 0.03             |       | 0.05 |     |
linearinterpolationwithannealing
τ forRepconsistencyloss
|     |     |                       |                      |     |     |     | τ 1 =0.1,τ | 2 =0.2 |     |     |
| --- | --- | --------------------- | -------------------- | --- | --- | --- | ---------- | ------ | --- | --- |
|     |     |                       | τ forcontrastiveloss |     |     |     |            | 0.2    |     |     |
|     |     | EMAofmomentumencoderE |                      |     |     |     |            | 0.99   |     |     |
θ−
|     |     |     | Diffusionsettings |     |     |                              | seeTable9 |     |     |     |
| --- | --- | --- | ----------------- | --- | --- | ---------------------------- | --------- | --- | --- | --- |
|     |     |     | Dataaugmentation  |     |     | FollowMoCov3(Chenetal.,2021) |           |     |     |     |
Table11: Hyper-parametersinFine-tuning. Weusestep-wiselydecayedlearningratewhenfine-tuningcon-
sistencymodel: inthestarting400ksteps,lr=1e-4,from400kto500k,lr=3e-5,andlr=8e-6thereafter. †: the
dropoutisemployedaftereachAttentionblockindecoder.
|     |               | DenoisingTraining(Table1) |                  |      | DenoisingTraining(Table2) |                  |       | ConsistencyTraining(Table4) |                 |              |
| --- | ------------- | ------------------------- | ---------------- | ---- | ------------------------- | ---------------- | ----- | --------------------------- | --------------- | ------------ |
|     | Dataset       |                           | ImageNet-256     |      |                           | ImageNet-512     |       |                             |                 | ImageNet-256 |
|     | Bs            |                           |                  | 1024 |                           |                  | 1024  |                             |                 | 1024         |
|     | Trainingsteps |                           | 1000/2000K       |      |                           |                  | 1000K |                             |                 | 700K         |
|     | Lr            |                           |                  | 1e-4 |                           |                  | 1e-4  |                             |                 | step-wisely  |
|     | Gradclip      |                           |                  | 0.5  |                           |                  | 0.5   |                             |                 | -            |
|     | Optimizer     |                           | AdamW(0.9,0.999) |      |                           | AdamW(0.9,0.999) |       |                             | AdamW(0.9,0.99) |              |
|     | Wd            |                           |                  | 0.01 |                           |                  | 0.01  |                             |                 | 0.01         |
0.5†
|                   | Dropout   |     |           | -   |     |     | -         |     |     |           |
| ----------------- | --------- | --- | --------- | --- | --- | --- | --------- | --- | --- | --------- |
|                   | Patchsize |     | 16×16     |     |     |     | 32×32     |     |     | 16×16     |
| Diffusionsettings |           |     | SeeTable9 |     |     |     | SeeTable9 |     |     | SeeTable9 |
|                   | EMAvalue  |     | 0.9999    |     |     |     | 0.9999    |     |     | 0.9999    |
Dataaugmentation HorizontalFlip HorizontalFlip HorizontalFlip
Impact of auxiliary loss in training consistency model. In Table 13a, we compare consistency
modelstrainedwithoutauxiliaryloss(equation9)orwithoutloadingRCMweights. Weusepre-
trainedweightsfromTable1at600Kstep.
Impactoftemperaturevalue. Wecomparedifferenttemperaturesettingsforrepresentationcon-
sistency loss (1) No representation consistency loss (2) τ = τ = 0.1: fixed temperature 0.1, (3)
|     |     |     |     |     |     |     | 1 2 |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
τ = 0.5: linearinterpolationwithτ = 0.5,and(4)Ours: linearinterpolationwithτ = 0.2. We
| 2   |     |     |     | 2   |     |     |     |     |     | 2   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
displayresultsin13b.
Impactofpre-traininglossterms. InTable13c,weconductedadetailedablationstudytoisolate
thecontributionofeachlosstermtothefinaldownstreamgenerationperformance. Weobservethat
removing the contrastive loss causes performance to degrade severely, even more so than training
fromscratch. Thisisbecausetheencoderfailstolearneffectivevisualsemantics,ultimatelyleading
Table12:Ablationstudiesonauxiliaryloss,temperaturevalueandpre-traininglossterms.
|     | Model   | CM  |     | Model          | DM    | CM    |     | Model    |     | DM CM       |
| --- | ------- | --- | --- | -------------- | ----- | ----- | --- | -------- | --- | ----------- |
|     | Scratch | NaN |     | w/oconsistency | 58.18 | 56.41 |     | EPG-B/16 |     | 52.67 46.99 |
w/oaux 129.16 τ1=τ2=0.1 52.79 46.44 w/oconsistency 58.18 56.41
w/oRCM 65.05 τ1=0.1,τ2=0.5 56.22 45.69 w/oconstrast 115.48 117.63
|     | EPG-B/16 | 36.75 | τ1=0.1,τ2=0.2 |     | 52.67 | 46.99 |     | Scratch |     | 77.25 NaN |
| --- | -------- | ----- | ------------- | --- | ----- | ----- | --- | ------- | --- | --------- |
(a) Auxiliaryloss. (b) TemperaturevalueofRCL. (c) Pre-traininglossterm.
16

PublishedasaconferencepaperatICLR2026
tocollapsedrepresentationacrossdifferentnoiselevels. Incontrast,amodeltrainedfromscratchis
notconstrainedbythispoorinitialization,makingiteasiertooptimize.
Impactoftheflexibilityofencoder. Weusepre-trainedRCMweightsfromTable1at600Kstep
andadopttheXLarchitectureduringfine-tuning. Specifically,wecomparethreedifferentsettings:
(1)Frozen:thepre-trainedencoderisfrozenandonlydecoderparametersareupdated. (2)Lrd=0.5:
weapplythelayer-wiselearningratedecaytoencoder,whereshallowlayers(e.g. patchembedding
layer)havesmallerlearningratewhiledeeperlayers(e.g. lastViTblock)havelargerlearningrate.
(3)Default: defaultsettinginourexperiments,wheretheencoderistrainedalongsidedecoderwith
a constant learning rate. For reference, we also present the FID of diffusion model trained from
scratch. TheresultsaredisplayedinTable13.
The performance improves as encoder parameters are updated with greater flexibility. This result
indicatesthatthepixelreconstructioninherentindenoisingrequirestheencodertosupplylow-level
information,acapabilityitmustadaptfromitsinitialpre-trainingonhigh-levelsemantics.
D DETAILED QUALITATIVE RESULTS
Training dynamics of downstream models. We display the FID scores of downstream models
withrespecttotrainingstepsinFigure7.
Visualization of diffusion model encoder features. To provide an intuitive comparison between
our EPG diffusion variant and the one trained from scratch. We visualize output of their encoder
featuresrespectivelyinFigure5and 6.Theresultsshowcasetheencoderfeaturesfromourdiffusion
modelyieldsstrongersemanticstructure.
E SEMANTICS LEARNED BY RCM ON NOISY SAMPLES.
TodemonstratethattheRCMencodesnoisysamplesintomeaningfulrepresentations,wecompute
theper-channelstandarddeviationoftheℓ -normalizedencoderoutputsaveragedacross1000sam-
2
plesatvarioustimesteps. ForRCM,thechannel-wisestdapproximates √1 ,wheredisthefeature
d
dimension. Incontrast,theencodertrainedsolelywithcontrastivelossexhibitsnear-zerostdacross
channelsatvaryingnoiselevels,indicatingarepresentationcollapse,asnotedinpriorwork(Chen
&He,2020).
F QUALITATIVE RESULTS
Wedisplaymorequalitativeresultsinfigures9101112131415161718.Imagesaredownsampled
andcompressedtooptimizestorageefficiency.
17

PublishedasaconferencepaperatICLR2026
Noise decrease
Figure5:VisualizingencoderfeaturesofEPG-XLdiffusionvariant.
Noise decrease
Figure6:Visualizingencoderfeaturesofdiffusionmodeltrainedfromscratch.
Figure7:Trainingprogressofdownstreamgenerativemodels:(Left)EPG-XLdiffusionvariant,(Right)EPG-
Lconsistencyvariant.
18

PublishedasaconferencepaperatICLR2026
Table13:Trade-offbetweentheflexibilityofandfaith-
fulnesstoencoderrepresentation.
Encoder FID
Default 12.46
Lrd=0.5 18.56
Frozen 22.44
Figure 8: Avg per-channel std of RCM’s outputs at
varyingtimesteps.
Figure9:ImagesgeneratedbyEPG-Lviaone-stepsampling.
19

PublishedasaconferencepaperatICLR2026
Figure10:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance4.5,
class1.
Figure11:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance4.5,
class22.
Figure12:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance2.5,
class89.
20

PublishedasaconferencepaperatICLR2026
Figure13:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance4.5,
class207.
Figure14:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance4.5,
class250.
Figure15:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance4.5,
class429.
21

PublishedasaconferencepaperatICLR2026
Figure16:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance4.5,
class620.
Figure17:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance4.5,
class812.
Figure18:UncuratedsamplesgeneratedbyEPG-XL.32-stepHeunODEsampler,classifier-freeguidance3.5,
class933.
chen2025s2guidancestochasticselfguidance,chen2025taming
22