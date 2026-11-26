ThisICCVpaperistheOpenAccessversion,providedbytheComputerVisionFoundation.
Exceptforthiswatermark,itisidenticaltotheacceptedversion;
thefinalpublishedversionoftheproceedingsisavailableonIEEEXplore.
Phantom: Subject-Consistent Video Generation via Cross-Modal Alignment
|     | LijieLiu∗ |     | TianxiangMa∗             |          | BingchuanLi∗† |        | ZhuoweiChen∗ |            | JiaweiLiu |     |     |     |
| --- | --------- | --- | ------------------------ | -------- | ------------- | ------ | ------------ | ---------- | --------- | --- | --- | --- |
|     |           |     | GenLi                    | SiyuZhou |               | QianHe |              | XinglongWu |           |     |     |     |
|     |           |     | IntelligentCreationTeam, |          |               |        | ByteDance    |            |           |     |     |     |
https://phantom-video.github.io/Phantom/
|                |                      | Abstract       |                 |               |                   |     |           | Text-to-video |     |            |     |     |
| -------------- | -------------------- | -------------- | --------------- | ------------- | ----------------- | --- | --------- | ------------- | --- | ---------- | --- | --- |
| The continuous | development          |                | of foundational |               | models for        |     |           | ng            |     |            |     |     |
|                |                      |                |                 |               |                   |     |           | wi            |     | Text-modal |     |     |
| v id e o g e   | n e r a t i o n is e | v o lvi n g in | to va r io u    | s a p p l ica | ti o n s , w i th |     | mpt follo |               |     |            |     |     |
Alignment
| su b j ec t- | c o n s i s t e nt v id | e o g e ne | ra tio n s ti ll | i n t h e | ex p l o r a to r | y   |     |     |     |     |     |     |
| ------------ | ----------------------- | ---------- | ---------------- | --------- | ----------------- | --- | --- | --- | --- | --- | --- | --- |
Pro
| stage. | We refer to | this as | Subject-to-Video, |     | which ex- |     |     |     |     |     |     |     |
| ------ | ----------- | ------- | ----------------- | --- | --------- | --- | --- | --- | --- | --- | --- | --- |
tractssubjectelementsfromreferenceimagesandgenerates
Balanced
Subject-to-video
| subject-consistentvideosfollowingtextualinstructions. |     |     |     |     | We  |     |     |     |     |     |     |     |
| ----------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
V
b e l ie v e t h a t t h e e s s e n c e o f s u b j e c t - t o - v id e o l i e s i n b a l a n c i n g ision consistency
| t h e d u a l | - m o d a l p r o m  | p t s o f t e   | x t a n d i m     | a g e , th e | r e b y d e e p l   | y   |     |     |     |           |           |     |
| ------------- | -------------------- | --------------- | ----------------- | ------------ | ------------------- | --- | --- | --- | --- | --------- | --------- | --- |
|               |                      |                 |                   |              |                     |     |     |     |     | I m a g e | -m o d al |     |
| a n d s i m u | l ta n e o u s l y a | l i g n i n g b | o t h t e x t a n | d v i s u a  | l c o n t e n t . T | o   |     |     |     |           |           |     |
t h i s e n d , w e p r o p o s e P h a n t o m , a u n i fi e d v i d e o g e n e r a t i o n A l ig n m e n t
| framework | for both | single- | and multi-subject |     | references. |     |     |     |     |     |     |     |
| --------- | -------- | ------- | ----------------- | --- | ----------- | --- | --- | --- | --- | --- | --- | --- |
Image-to-video
| Building | on existing | text-to-video | and | image-to-video | ar- |     |     |     |     |     |     |     |
| -------- | ----------- | ------------- | --- | -------------- | --- | --- | --- | --- | --- | --- | --- | --- |
chitectures,weredesignthejointtext-imageinjectionmodel
Figure1.Relationshipincross-modalvideogenerationtasks.
anddriveittolearncross-modalalignmentviatext-image-
| video triplet               | data. | The proposed | method     | achieves | high-    |     |     |     |     |     |     |     |
| --------------------------- | ----- | ------------ | ---------- | -------- | -------- | --- | --- | --- | --- | --- | --- | --- |
| fidelity subject-consistent |       | video        | generation | while    | address- |     |     |     |     |     |     |     |
ingissuesofimagecontentleakageandmulti-subjectcon- Sora[28,36,41,60,64],whichhavedemonstratedpromis-
fusion. Evaluationresultsindicatethatourmethodoutper- ing visual effects and are paving the way for a new era in
forms other state-of-the-art closed-source commercial so- ArtificialIntelligenceGeneratedContent.
| lutions. | Inparticular, | weemphasizesubjectconsistencyin |     |     |     |            |     |              |       |            |        |       |
| -------- | ------------- | ------------------------------- | --- | --- | --- | ---------- | --- | ------------ | ----- | ---------- | ------ | ----- |
|          |               |                                 |     |     |     | Currently, |     | foundational | video | generation | models | focus |
human generation, covering existing ID-preserving video mainly on two major tasks: text-to-video[36] and image-
generationwhileofferingenhancedadvantages. to-video[2]. Text-to-video(T2V)leverageslanguagemod-
elstounderstandinputtextinstructionsandgeneratevisual
contentdescribingtheexpectedcharacters,movements,and
1.Introduction
|     |     |     |     |     |     | backgrounds. |     | While | it allows | for creative | and | imagina- |
| --- | --- | --- | --- | --- | --- | ------------ | --- | ----- | --------- | ------------ | --- | -------- |
tivecontentcombinations,itoftenstruggleswithgenerating
| The rise | of diffusion | models | [18, 39] | is rapidly | reshap- |     |     |     |     |     |     |     |
| -------- | ------------ | ------ | -------- | ---------- | ------- | --- | --- | --- | --- | --- | --- | --- |
consistentlypredictableresultsduetoinherentrandomness.
| ing the | field of generative |     | modeling | at an | astonishing |     |     |     |     |     |     |     |
| ------- | ------------------- | --- | -------- | ----- | ----------- | --- | --- | --- | --- | --- | --- | --- |
Ontheotherhand,image-to-video(I2V)typicallyprovides
| pace. Among | them, | the advancements |     | in video | generation |     |     |     |     |     |     |     |
| ----------- | ----- | ---------------- | --- | -------- | ---------- | --- | --- | --- | --- | --- | --- | --- |
thefirstframeofanimagealongwithoptionaltextdescrip-
| broughtbydiffusionmodelsareparticularlyremarkable. |     |     |     |     | In  |                                                |     |     |     |     |     |     |
| -------------------------------------------------- | --- | --- | --- | --- | --- | ---------------------------------------------- | --- | --- | --- | --- | --- | --- |
|                                                    |     |     |     |     |     | tionstotransformastaticimageintoadynamicvideo. |     |     |     |     |     | Al- |
thevisualdomain,videogenerationrequirestopaymoreat-
|     |     |     |     |     |     | though | it is | more controllable, |     | the content | richness | is of- |
| --- | --- | --- | --- | --- | --- | ------ | ----- | ------------------ | --- | ----------- | -------- | ------ |
tentiontothecontinuityandconsistencyofmultipleframes
|     |     |     |     |     |     | ten limited |     | by the strict | “copy-paste” | [4, | 41] nature | of the |
| --- | --- | --- | --- | --- | --- | ----------- | --- | ------------- | ------------ | --- | ---------- | ------ |
comparedtoimagegeneration,whichposesadditionalchal-
|     |     |     |     |     |     | firstframe. |     | Wetermtheprocessofsubject-consistentvideo |     |     |     |     |
| --- | --- | --- | --- | --- | --- | ----------- | --- | ----------------------------------------- | --- | --- | --- | --- |
lenges. Inspiredbythescalinglawsoflargelanguagemod-
generationassubject-to-video(S2V)[4,23,26,35],which
| els [37, | 52, 59], the | focus of | video generation |     | has shifted |          |           |     |              |          |     |          |
| -------- | ------------ | -------- | ---------------- | --- | ----------- | -------- | --------- | --- | ------------ | -------- | --- | -------- |
|          |              |          |                  |     |             | involves | capturing | the | subject from | an image | and | flexibly |
towardsinvestigatingfoundationallargemodels,similarto
generatingavideobasedontextprompts,whilecombining
|     |     |     |     |     |     | the diversity |     | and controllability |     | of joint | image and | text in- |
| --- | --- | --- | --- | --- | --- | ------------- | --- | ------------------- | --- | -------- | --------- | -------- |
∗EqualContributions
†ProjectLead puts. As shown in Figure 1, its essence lies in balancing
14951

Figure 2. Subject-consistent video generation examples using our method, with reference images and corresponding generated video
frames(textpromptsomitted).Thelastthreerowsshowmultiplereferencesubjects.
text-image dual-modal prompts, requiring the model to si- mentarymaterial). Therefore,subject-consistentgeneration
multaneouslyaligntextinstructionsandimagecontents. requiresaspecializedvideomodelforunifiedprocessing.
However, the research on subject consistency in video Specifically,thesubject-consistentvideogenerationtask
generation tasks still lags behind image generation scenar- aims to deeply and simultaneously align the content de-
ios.Astext-to-image(T2I)foundationmodels[11,29]have scribedinthetextandimages. Toachievethis,wepropose
matured,subject-to-image(S2I)hasevolvedfromparame- adatapipelinefortheS2Vtask,producingtrainingdatain
teroptimizationmethods[20,45]toadapter-basedtraining theformoftext-image-videotriplets. Twokeyissuesmust
approaches [21, 61], to unified image editing approaches be addressed. First, prevent the leakage of image content
[5, 15, 58], achieving impressive results (refer to Sec 2.2). intothegeneratedvideo. Somemethods[4,16,23,30,62]
ThemoststraightforwardwaytoimplementS2Vistocom- samplekeyframesfromavideoasimageconditionstore-
bineS2IwithI2V,buttherearetwomainlimitations. First, constructthevideo,butthisallowsthemodeltocopy-paste
S2I has greater difficulty in learning subject consistency image content, reducing text responsiveness. While some
comparedtoS2V,astheS2Vtrainingdatanaturallyinclude approachesenhancedatathroughtransformations[4], they
multi-view dynamic variations, allowing for better under- fail to address the rigid properties and overall lighting of
standing of the subject. Second, transitioning from S2I to the image. We focus on constructing cross-video multi-
I2V can lead to information loss. For instance, when gen- subject pairs to ensure that subjects exhibit non-rigid de-
eratingaback-to-frontviewmotion,thesubject’sIDinfor- formations and color variations while maintaining content
mation may be lost because the first frame lacks it, which matching. Second, address the issue of confusion arising
hinders I2V from maintaining ID consistency (see supple- from multi-subject generation. Specifically, when similar
14952

…
caption
|     |     |     |     |     |     |     | Filter |     |     |     | Detection |     | Matching |     |
| --- | --- | --- | --- | --- | --- | --- | ------ | --- | --- | --- | --------- | --- | -------- | --- |
VLM
| video source |        |           |     |        |     |               | Drop |               | LLM             |     |     |     |     | CLIP |
| ------------ | ------ | --------- | --- | ------ | --- | ------------- | ---- | ------------- | --------------- | --- | --- | --- | --- | ---- |
|              |        | Scene Cut |     |        |     |               |      |               |                 |     |     | …   |     | …    |
|              |        |           |     | Clip-2 |     |               |      | C l ip - 1 :  | A   woman in a  |     |     |     |     |      |
|              | sample |           |     | …      |     | Lowaesthetics |      |               |                 |     |     |     |     |      |
|              |        |           |     |        |     | Lowquality    |      | pi n k  s h   | i rt ,          |     |     |     |     |      |
a girl in a white and
|     | …   |     |     |     |     | Low motion strength |     | purple shirt |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | ------------------- | --- | ------------ | --- | --- | --- | --- | --- | --- |
Video subtitles
|     |     |     |     |     |     |     |     | Clip-2: a woman in a  |     | alignment |     | …   |     | …   |
| --- | --- | --- | --- | --- | --- | --- | --- | --------------------- | --- | --------- | --- | --- | --- | --- |
pink shirt and purple
leggings,
|     |     |     |     | Clip-1 |     |     |     | a young girl in a light  |     |     |     |     |     |     |
| --- | --- | --- | --- | ------ | --- | --- | --- | ------------------------ | --- | --- | --- | --- | --- | --- |
purple shirt
A long video Video clips Subjecttermextraction Subject detection Cross-pairdata
Figure 3. Data processing pipeline for cross-modal video generation. The process involves filtering, adding captions, detection, and
matchingstagestoextractsubjectsfromvideoclipsandalignthemwiththetextprompts,ensuringconsistentvideogeneration.
subjectstriggeridenticaltextualdescriptions,itcanleadto text-to-video (T2V) and image-to-video (I2V); (2) Phan-
contentambiguity. Toresolvethis,weemphasizeddistinct tomoffersafeasiblepathforS2V,focusingonhigh-quality
descriptionsofthesubjects’appearancesinthevideo. The alignmentofbothtextualandvisualcontent.
appearancesofmultiplesubjectsshouldbedistinguishable Technology. (1) A new data pipeline constructs cross-
and precisely match the contents of the sampled reference modalalignedtripletdata,effectivelyaddressingtheissues
images. Furthermore,webuildarephrasertorephraseuser ofinformationleakageandcontentconfusion;(2)Phantom
promptstoincludedetailedimagedescriptions. offersaunifiedframeworkforgeneratingvideosfromboth
singleandmultiplesubjectreferences,utilizingdynamicin-
| Our | model | design | is based | on  | two primary |     | considera- |     |     |     |     |     |     |     |
| --- | ----- | ------ | -------- | --- | ----------- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- |
tions: (1) How to simply and effectively extend a video jectionschemeofvariousconditionsatitscore.
foundation model to support S2V capabilities; (2) How to Significance. (1)Phantomdemonstratessuperiorgener-
achieve a unified framework for single- and multi-subject ation quality, bridging the gap between academic research
consistency generation. Thus, we redesigned the image- and proprietary commercialization; (2) the unified consis-
tencygenerationparadigmcoverssubtaskssuchasIDgen-
| text | joint injection |     | model | based | on pre-trained |     | T2V and |     |     |     |     |     |     |     |
| ---- | --------------- | --- | ----- | ----- | -------------- | --- | ------- | --- | --- | --- | --- | --- | --- | --- |
I2V models [31] to ensure effective cross-modal learning. erationanddemonstratessignificantadvantages,indicating
Specifically, our method is built on the MMDiT [11] ar- thatPhantom-likesolutionshavebroadprospectsinscenar-
chitecture. Referringto[55], fullself-attentionisreplaced iossuchasthefilmindustryoradvertisingproduction.
| withwindowattentiontoreducecomputationalcosts. |     |     |     |     |     |     | VAE |     |     |     |     |     |     |     |
| ---------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
2.RelatedWork
| [10] | and CLIP | [63] | are used | to encode |     | the reference | im- |     |     |     |     |     |     |     |
| ---- | -------- | ---- | -------- | --------- | --- | ------------- | --- | --- | --- | --- | --- | --- | --- | --- |
ages,andtheencodedresultsarefedintothevideoandtext
2.1.Videofoundationmodel
| branchesofMMDiT,respectively. |     |     |     |     | TheVAElatentprovides |     |     |     |     |     |     |     |     |     |
| ----------------------------- | --- | --- | --- | --- | -------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
low-level detail information, while CLIP offers high-level Earlylatentdiffusionmodels(LDM)[43]typicallyutilized
semantic information. Additionally, we introduced a dy- U-Net [44] architectures, such as the open-source Stable
namicinformationinjectionstrategyduringattentioncalcu- Diffusion 1.5 [43]. Temporal modules were later added to
lation, allowingtheinsertionofoneormorereferenceim- these models, evolving them into video generation models
ageswithoutaffectingthewindowsizeandpositionencod- like Make-A-Video [48], SVD [2], and Animatediff [13].
ing[49],achievingaunifiedmodelarchitectureforsingle- TheDiT[39]architecture,guidedbyscalinglaws,hasledto
andmulti-subjectconsistentvideogeneration. thedevelopmentofmorevisionfoundationmodels.Among
In addition, for the S2V task, we constructed evalua- these, Stable Diffusion 3 introduced MMDiT [11], a dual-
tion datasets for portrait IDs, single subjects, and multiple stream DiT architecture, which has been adopted in open-
|           |     |           |               |     |            |     |          | source | video | generation | projects | such as CogvideoX |     | [60], |
| --------- | --- | --------- | ------------- | --- | ---------- | --- | -------- | ------ | ----- | ---------- | -------- | ----------------- | --- | ----- |
| subjects, | and | developed | corresponding |     | evaluation |     | metrics. |        |       |            |          |                   |     |       |
Since the performance of some open-source reproducible HunyuanVideo[28]andSeedVR[55].
| projects | [4, | 16, 23, | 30, 62] | has | not yet | matched | that of |     |     |     |     |     |     |     |
| -------- | --- | ------- | ------- | --- | ------- | ------- | ------- | --- | --- | --- | --- | --- | --- | --- |
2.2.Subject-consistencyimagegeneration
closed-sourcecommercialsolutions[27,35,40,41,54],our
focusisoncomparingwithcommercialmethods. Overall, In recent years, significant progress has been made
ourproposedPhantomhasthefollowingcontributions: in subject-consistent generation for image tasks.
Concepts. (1) We are the first to clearly define the Optimization-based methods [12, 19, 20, 45, 46] training
subject-to-video(S2V)taskandclarifyitsrelationshipwith bind image content with special identifiers for text-to-
14953

|     | Video |     | 3D VAE  |     | +   | ⊕   |     |               |     |     |
| --- | ----- | --- | ------- | --- | --- | --- | --- | ------------- | --- | --- |
|     | Input |     | Encoder |     |     |     |     | Vision Branch |     |     |
Noise
|     | Reference |     | Vision  |     |     |     |     |                       | 3D VAE  | Video  |
| --- | --------- | --- | ------- | --- | --- | --- | --- | --------------------- | ------- | ------ |
|     |           |     |         |     |     |     | 𝑡   | Window Self Attention |         |        |
|     | Images    |     | Encoder |     |     |     |     |                       | Decoder | Output |
|     | Text      |     |         |     |     |     |     | Text Branch           |         |        |
⊕
|     | Prompt  |      | LLM |     |            |     |     |               |     |     |
| --- | ------- | ---- | --- | --- | ---------- | --- | --- | ------------- | --- | --- |
|     | Triplet | Data |     |     | Input Head |     |     | MMDiT Block×𝑵 |     |     |
Figure4. OverviewofthePhantomarchitecture. Tripletdataisencodedintolatentspaceattheinputhead,andaftercombination,itis
processedthroughmodifiedMMDiTblockstolearnthealignmentofdifferentmodalities.
image generation. A notable work in the training and main state-of-the-art. Therefore, comparing the perfor-
inference paradigm is IP-Adapter [61], which freezes the mance with commercial closed-source solutions is crucial
basemodelweightswhileonlytrainingadditionaladapters forevaluatingthesuperiorityoftheproposedmethod.
| to   | achieve  | subject-consistent |          | generation. |        | This approach  | is   |           |     |     |
| ---- | -------- | ------------------ | -------- | ----------- | ------ | -------------- | ---- | --------- | --- | --- |
| also | widely   | used               | in tasks | requiring   | facial | ID consistency |      | 3.Phantom |     |     |
| [6,  | 14, 56]. | However,           | these    | solutions   | often  | rely on        | CLIP |           |     |     |
[7] or DINO [38] for extracting image semantics, leading This section introduces the specific implementation of
to a trade-off between low-level detail reconstruction Phantom. The first subsection describes how to construct
and flexible text response. Recent advancements have cross-modal alignment training data, emphasizing the cre-
unified image generation and editing tasks [5, 15, 34, 58], ation of cross-pair text-image-video triplets to address the
enabling various types of editing tasks within a single ”copy-paste”issue. Thesecondsubsectionpresentsthede-
signandconsiderationsofthePhantomarchitecture,focus-
| model, | includingsubject-consistent |     |     |     | generation. | Compared |     |     |     |     |
| ------ | --------------------------- | --- | --- | --- | ----------- | -------- | --- | --- | --- | --- |
to adapter-based approaches, this method deeply learns ingonhowsingleandmultiplesubjectfeaturesaredynam-
image-text alignment, fully leveraging foundation models icallyinjectedintotheframework. Thethirdsubsectionin-
andresolvingdegradationissuesfrommultipleadapters. troduces key training settings and inference techniques to
ensuretheefficientimplementationofS2Vcapabilities.
2.3.Subject-consistencyvideogeneration
3.1.DataPipeline
| From | recent | research | developments, |     | the | advancement | of  |     |     |     |
| ---- | ------ | -------- | ------------- | --- | --- | ----------- | --- | --- | --- | --- |
video generation capabilities and algorithmic innovations To achieve subject-to-video (S2V) generation, we con-
tends to lag behind image tasks. Similar to image consis- structed a triplet data structure of text-image-video for
tency techniques, Kling [27] has released an optimization- cross-modal learning (Figure 3), ensuring that videos are
based video generation method for facial ID consistency, paired with both images and text. First, we sampled long
which requires uploading multiple videos of the same videos from Panda70M [3] and in-house sources. These
person for optimization, resulting in significant computa- videoswerecutintosingle-scenesegmentsusingAutoShot
tional costs. Adapter-based approaches have also been [65]andPySceneDetect[51],andanyclipswithlowqual-
attempted for video ID consistency tasks, such as ID- ity,aesthetics,ormotionlevelswerefilteredout. Next,we
Animator [16] and ConsisID [62]. However, these works usedGemini[50]togeneratecaptionsforthefilteredvideo
havebeenvalidatedonsmalldatasets(around10k), which clips, focusing on describing the subjects’ appearance, be-
limits their ability to fully align facial information with havior, and the scene. Further, the LLM [37] is utilized to
text descriptions. Recent works like ConceptMaster [23], analyze the caption and extract the subject words with ap-
MovieWeaver [30], and VideoAlchemist [4] have demon- pearance descriptions, which are used as prompts for the
strated capabilities in generating consistent multi-subject VLM[1]toobtainthesubjectdetectionboxesoftherefer-
videos in general scenarios. However, there are currently enceframes. Atthispoint, thedescriptionsofthesubjects
no open-source methods for the S2V task, and commer- inthecaptionscanbeexactlyalignedwiththesubjectele-
cial software’s S2V capabilities [27, 35, 40, 41, 54] re- mentsdetectedinthereferenceimages.
14954

𝑸 𝑲 𝑽 After constructing the cross-paired data pipeline, fur-
𝒗𝒊𝒅 𝒗𝒊𝒅 𝒗𝒊𝒅
|       |         |         |         | ther segmentation   |          | is required |       | based         | on application |              | scenar- |
| ----- | ------- | ------- | ------- | ------------------- | -------- | ----------- | ----- | ------------- | -------------- | ------------ | ------- |
|       |         |         |         | ios. These          | primary  | elements    |       | include       | people,        | animals,     | ob-     |
| 𝑸     |         |         |         | jects, backgrounds, |          | and         | more. | Additionally, |                | interactions |         |
| 𝒓𝒆𝒇_𝒗 | Window1 | Window2 | WindowN |                     |          |             |       |               |                |              |         |
|       |         |         |         | between             | multiple | elements    |       | can further   | categorize     |              | scenar- |
| 𝑲     |         |         | …       |                     |          |             |       |               |                |              |         |
𝒓𝒆𝒇_𝒗
|         |         |         |           | ios, such    | as multi-person |     | interactions, |             | human-pet |            | interac- |
| ------- | ------- | ------- | --------- | ------------ | --------------- | --- | ------------- | ----------- | --------- | ---------- | -------- |
| 𝑽 𝒓𝒆𝒇_𝒗 | 0 1 … 8 | 9 10 11 | 12 𝑀-2𝑀-1 |              |                 |     |               |             |           |            |          |
|         |         |         |           | tions, and   | human-object    |     | interactions. |             | By        | segmenting | the      |
|         |         |         |           | data sources | according       |     | to these      | application |           | scenarios, | we       |
single subject can quantitatively supplement missing data types. For ex-
D y na m ic … ample, virtual try-on applications require specific collec-
| 𝑣& in je ct | io n |     |     |     |     |     |     |     |     |     |     |
| ----------- | ---- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
…
or 0 7 𝑣& 8 9 10 𝑣& 𝑀-2𝑀-1𝑀 𝑣& tionsofmodelimagesandgarmentlayouts. Ultimately,we
obtainedcross-pairdataontheorderofonemillion,among
multiple subjects
|     |     |     | …   | whichthedatacontaininghumansubjectsaccountedforthe |     |     |     |     |     |     |     |
| --- | --- | --- | --- | -------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
𝑣& 𝑣'
… largest proportion. In addition, we also added a portion of
|     | 0 … 𝑣& 𝑣' | 7 8 𝑣& | 𝑣' 𝑀-2𝑀-1 𝑣& 𝑣' |     |     |     |     |     |     |     |     |
| --- | --------- | ------ | --------------- | --- | --- | --- | --- | --- | --- | --- | --- |
pairedimagedatatoincreasediversity.Thedatasourcesare
Subject200k[5]andOmniGen[58].
+rope3d
3.2.Framework
|     | 𝑸 𝑲       | 𝑽    | 𝑸 ( 𝑲 ( 𝑽 (    |     |     |     |     |     |     |     |     |
| --- | --------- | ---- | -------------- | --- | --- | --- | --- | --- | --- | --- | --- |
|     | 𝒕𝒆𝒙𝒕 𝒕𝒆𝒙𝒕 | 𝒕𝒆𝒙𝒕 | 𝒗 𝒊𝒅 𝒗 𝒊𝒅 𝒗 𝒊𝒅 |     |     |     |     |     |     |     |     |
ThePhantomarchitecture,showninFigure4,consistsofan
| 𝑸   |     |     | Windown | untrainedinputheadandatrainedMMDiTmodule.Thein- |     |     |     |     |     |     |     |
| --- | --- | --- | ------- | ----------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
𝒓𝒆𝒇_𝒄 Dynamic
|     |     |     | … … | putheadincludesa3DVAE[60]encoderandanLLM[59] |     |     |     |     |     |     |     |
| --- | --- | --- | --- | -------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
𝑲 injection
𝒓𝒆𝒇_𝒄
𝒇𝒕𝒆𝒙𝒕𝒄𝟏 𝒄𝟐 … 𝒇𝒗 𝒏 inheritedfromthevideofoundationmodel[31,55],which
| 𝑽     |     |     | 𝒊𝒅  |                                                      |     |     |     |     |     |     |     |
| ----- | --- | --- | --- | ---------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
| 𝒓𝒆𝒇_𝒄 |     |     |     | encodetheinputvideoandtext,respectively.Thevisionen- |     |     |     |     |     |     |     |
⊕
coder,critically,comprisesbothaVariationalAutoencoder
|     |     | 𝑙   |     | (VAE) [10] | and | CLIP | [42, 63]. | The | image | features | F   |
| --- | --- | --- | --- | ---------- | --- | ---- | --------- | --- | ----- | -------- | --- |
refv
|     |     |     |     | concatenatedwiththevideolatentsF |     |     |     |     | reusethe3DVAE |     |     |
| --- | --- | --- | --- | -------------------------------- | --- | --- | --- | --- | ------------- | --- | --- |
vid
|     | …       |     | …   |                             |             |     |        |        |                     |        |       |
| --- | ------- | --- | --- | --------------------------- | ----------- | --- | ------ | ------ | ------------------- | ------ | ----- |
|     |         |     | 𝑐   | to maintain                 | consistency |     | in the | visual | branch              | input. | Mean- |
|     |         |     |     | while,theimageCLIPfeaturesF |             |     |        |        | concatenatedwiththe |        |       |
|     | 𝒇 𝒕𝒆𝒙𝒕𝒇 | 𝒇 𝒏 |     |                             |             |     |        | refc   |                     |        |       |
𝒓𝒆𝒇_𝒄 𝒗 𝒊𝒅
|     |     |     |     | textfeaturesF | text | providehigh-levelsemanticinformation, |     |     |     |     |     |
| --- | --- | --- | --- | ------------- | ---- | ------------------------------------- | --- | --- | --- | --- | --- |
compensatingforthelow-levelfeaturesfromtheVAE.Fea-
WindowSelf Attention ture merging involves dimensional alignment, as detailed
below,
|     |     |               |     |     |            | Fl1+l2,c | =Fl1,c⊕Fl2,c,       |      |      |     | (1) |
| --- | --- | ------------- | --- | --- | ---------- | -------- | ------------------- | ---- | ---- | --- | --- |
|     |     |               |     |     |            | T        |                     | text | refc |     |     |
|     |     | OutputFeature |     |     | Ft+n,h,w,c |          | =Ft,h,w,c⊕Fn,h,w,c, |      |      |     |     |
(2)
|     |     |     |     |     | V   |     | vid |     | refv |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---- | --- | --- |
Figure 5. Dynamic injection strategy and attention calculation where⊕denotesconcatenation. Theconcatenatedfeatures
forsingleormultiplereferencesubjectsineachMMDiTblock. F and F are fed into the visual and text branches of
|     |     |     |     | T   | V   |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
MMDiT,andthemodelonlyseparatestheinjectedfeatures
duringthecalculationofattention.
Althoughthereferenceimagesandtextarealigned, the Specifically,theMMDiTblockisbasedon[31,55]and
referenceimagesaretakenfromspecificframeswithinthe improved for reference image input, primarily modifying
videos. Theseimage-videopairsaretermed”in-pair”data. the Attention [53] block, as shown in Figure 5. First, the
Some existing methods [4, 23] use in-pair data to train Q , K , V features calculated from F are divided
|     |     |     |     | vid | vid vid |     |     |     |     | vid |     |
| --- | --- | --- | --- | --- | ------- | --- | --- | --- | --- | --- | --- |
S2Vmodels,ensuringsubjectconsistencybetweenimages into windows of size 9. Then, the Q refv , K refv , V refv fea-
and videos. However, high visual similarity might cause tures calculated from F are dynamically concatenated
refv
themodeltodisregardtextprompts,resultingingenerated totheendofeachwindow,whilethein-situfeaturesarese-
videosthatsimplycopy-pastetheinputimages. Toaddress quentiallyshiftedtothestartofthenextwindow. Thisap-
this issue, we undertake an additional effort to further es- proachmaintainsthewindowstructurewhileensuringinter-
tablishpairingsbetweencross-videoclips. Weemploythe actionbetweenvideoandsubjectfeatureswithineachwin-
image embedder [47] of the improved CLIP architecture dow, as well as adaptive input for single- or multi-subject.
to score and pair subjects detected across different videos. Meanwhile, the Q , K , V features calculated from
|     |     |     |     |     |     | text | text | text |     |     |     |
| --- | --- | --- | --- | --- | --- | ---- | ---- | ---- | --- | --- | --- |
Pairswithscoresthatareexcessivelyhigh(indicatingalike- F and the Q , K , V features calculated from
|     |     |     |     | text |     | refc | refc | refc |     |     |     |
| --- | --- | --- | --- | ---- | --- | ---- | ---- | ---- | --- | --- | --- |
lihoodofcopy-pasting)ortoolow(indicatingdifferentsub- F aredynamicallyconcatenated.Aftercollectingallref-
refc
jects)areeliminated. erenceinformation,self-attentioniscalculatedwithineach
14955

Figure6.Videoqualityevaluation(left)anduserstudyresultsformulti-subjectconsistency(right).
window. Then, the dynamically injected reference image together with VAE features. Therefore, we set a relatively
features (including ref v and ref c) and the text features high dropout rate (0.7) for VAE during training to achieve
withineachwindowareextractedfromtheoutputfeatures balance. The total computational resources consumed ap-
andaveraged. Thisprocessensuresthatthedimensionsof proximately30,000GPU-hoursonA100.
the input and output features within the current block re- Inference settings. Phantom inference can accept 1 to 4
mainconsistent,therebyfacilitatingsubsequentblockcom- referenceimagesandgeneratecorrespondingvideosbyde-
putations. scribing the reference subjects using a given text prompt.
Notethatgeneratingwithmorereferencesubjectsmaylead
3.3.Trainingandinference
|     |     |     |     |     |     |     | to  | unstable | results. | To  | align with | the training | data, | the |
| --- | --- | --- | --- | --- | --- | --- | --- | -------- | -------- | --- | ---------- | ------------ | ----- | --- |
Trainingsetup. Weemployrectifiedflow(RF)[32,33]to text prompt used in inference must first be adjusted by a
construct the training objective and adjust the noise distri- rephraser to ensure it accurately describes the appearance
butionsampling[11]. RFaimstolearnanappropriateflow and behavior of each reference subject, avoiding confu-
field,enablingthemodeltoefficientlyandhigh-qualitygen- sion between similar subjects (see supplementary materi-
als). TheEulermethodisusedforsamplingover50steps,
| erate | meaningful | data samples |     | from noise. | In  | the forward |     |     |     |     |     |     |     |     |
| ----- | ---------- | ------------ | --- | ----------- | --- | ----------- | --- | --- | --- | --- | --- | --- | --- | --- |
processoftraining, noiseisaddedtocleandatax togen- andtheclassifier-freeguidance[17]separatestheimageand
0
erate x = (1−t)·x +t·ϵ, where ϵ is Gaussian noise text conditions. The denoised output at each step is given
|             | t                | 0       |         |            |          |              |     |     |     |     |     |     |     |     |
| ----------- | ---------------- | ------- | ------- | ---------- | -------- | ------------ | --- | --- | --- | --- | --- | --- | --- | --- |
| with        | the distribution | N(0,I)  |         | and t is a | randomly | sampled      | by, |     |     |     |     |     |     |     |
| step scaled | to               | a value | between | 0 and 1    | based    | on the total |     |     |     |     |     |     |     |     |
|             |                  |         |         |            |          |              |     |     |     | =x⊘ | (xI | −x⊘ |     |     |
steps (T=1000). The model predicts velocity v to regress x +ω )
|                                  |            |            |         |                  |     | t           |                                            |                   | t−1                           | t−1           | 1      | t−1 t−1           |            | (5)    |
| -------------------------------- | ---------- | ---------- | ------- | ---------------- | --- | ----------- | ------------------------------------------ | ----------------- | ----------------------------- | ------------- | ------ | ----------------- | ---------- | ------ |
| velocityu                        | =dx        | /dt,andv   |         | isrepresentedby, |     |             |                                            |                   |                               | +ω            | (xT I  | −xI ),            |            |        |
|                                  | t          | t          | t       |                  |     |             |                                            |                   |                               |               | 2 t− 1 | t−1               |            |        |
|                                  |            | v =G       | (x ,t,F | ,F               | ).  | (3)         |                                            | x⊘                |                               |               |        |                   | xI         |        |
|                                  |            | t          | θ t     | T V              |     |             | where                                      |                   | is the                        | unconditional |        | denoising output, |            | is     |
|                                  |            |            |         |                  |     |             |                                            | t−1               |                               |               |        |                   |            | t−1    |
|                                  |            |            |         |                  |     |             | the                                        | image-conditioned |                               | denoising     |        | output, and       | xTI        | is the |
| Thus,theRFtraininglossisgivenby, |            |            |         |                  |     |             |                                            |                   |                               |               |        |                   | t−1        |        |
|                                  |            |            |         |                  |     |             | jointtext-imageconditioneddenoisingoutput. |                   |                               |               |        |                   | Theweights |        |
|                                  |            | L          | =∥v     | −u ∥2.           |     | (4)         | ω                                          | andω              | aresetto3and7.5,respectively. |               |        |                   |            |        |
|                                  |            | mse        |         | t t              |     |             | 1                                          | 2                 |                               |               |        |                   |            |        |
|                                  | v          |            |         |                  |     |             | 4.Experiments                              |                   |                               |               |        |                   |            |        |
| Notably,                         | t includes | additional |         | (n)-dimensional  |     | features at |                                            |                   |                               |               |        |                   |            |        |
thetail(refertoEq.2),whichdoesnotparticipateintheloss
4.1.Evaluationmaterials
| calculation. | Themodeltrainingisconductedintwophases: |     |     |     |     |     |     |     |     |     |     |     |     |     |
| ------------ | --------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
the first phase trains for 50k iterations at 256p/480p reso- Phantomcanbefine-tunedfromanyvideogenerationbase
lution,andthesecondphaseincorporatesmixed720pdata, model [31, 55]. The T2V and I2V pre-training stages are
training for an additional 20k iterations to enhance higher excluded from this evaluation. We focus on assessing the
resolution generation capabilities. Additionally, since one subject consistency generation capability, with additional
ofthetrainingobjectivesofVAEispixel-levelreconstruc- independentevaluationsforfaceID-basedvideogeneration.
tion, theCLIPfeaturescanbeovershadowedwhentrained Duetothelackofanestablishedbenchmarkforsubject-to-
14956

0.2udiV
0.2udiV
1.2akiP
1.2akiP
|     | 6.1gnilK |     |     |     | 6.1gnilK |     |     |     |     |     |
| --- | -------- | --- | --- | --- | -------- | --- | --- | --- | --- | --- |
sruO
sruO
The little white dog is bouncing and running from a distance, with the living room in the  This laptop is hovering in the air and spinning.
background, blinking its eyes and smiling at the camera.
|     | 0.2udiV |     |     |     |     | .2udiV |     |     |     |     |
| --- | ------- | --- | --- | --- | --- | ------ | --- | --- | --- | --- |
0
|     | 1.2akiP |     |     |     |     | 1.2akiP |     |     |     |     |
| --- | ------- | --- | --- | --- | --- | ------- | --- | --- | --- | --- |
6.1gnilK
6.1gnilK
sruO
sruO
A man and a dog are playing frisbee in the park. A woman strolls in the park wearing a dress, with a large area of beautiful flowers in the
background.
|     | DIsisnoC |     |     |     | DIsisnoC |     |     |     |     |     |
| --- | -------- | --- | --- | --- | -------- | --- | --- | --- | --- | --- |
ouliaH
ouliaH
|     | sruO |     |     |     | sruO |     |     |     |     |     |
| --- | ---- | --- | --- | --- | ---- | --- | --- | --- | --- | --- |
A man in a black suit, paired with a white shirt and a dark tie, is walking along a busy city street. He is
A little girl in a green and yellow dinosaur costume is bouncing up and down on the sofa. The living room
carrying a steaming cup of coffee in one hand. The street is lined with tall buildings and bustling with  was bright and the sunlight entered through nearby windows. A warm light emanates from the scene.
|     | people. |     |     |     |     | The walls are painted light blue. |     |     |     |     |
| --- | ------- | --- | --- | --- | --- | --------------------------------- | --- | --- | --- | --- |
Figure7. Comparisonresultsshowing,fromtoptobottom,singlesubject,multi-subject,andfacialID-consistentvideogeneration,with
fouruniformlysampledframesdisplayedineachcase.
video,weconstructedaspecifictestsetanddefinedevalua- ities of Vidu [54], Pika [40], and Kling [27]. For the
tionmetricsaccordingly. ID-preserving video generation task, the commercial tool
Wecollected50referenceimagesfromdifferentscenar- Hailuo[35]demonstratedimpressiveresults. Wealsoeval-
uatedanexcellentopen-sourcealgorithmConsisID[62].
ios,coveringhumans,animals,products,environments,and
| clothing. | Each reference | image is | paired with 3 | different |     |     |     |     |     |     |
| --------- | -------------- | -------- | ------------- | --------- | --- | --- | --- | --- | --- | --- |
4.2.Quantitativeresults
| textprompts.                              | Toensureconfidenceineachcase,eachtext- |     |           |     |     |     |     |     |     |     |
| ----------------------------------------- | -------------------------------------- | --- | --------- | --- | --- | --- | --- | --- | --- | --- |
| imagepairisgeneratedwiththreerandomseeds, |                                        |     | resulting |     |     |     |     |     |     |     |
WeclassifytheS2Vevaluationmetricsintothreemajorcat-
| in a total | of 450 videos. | For scenarios | with multiple | ref- |          |               |                        |     |             |     |
| ---------- | -------------- | ------------- | ------------- | ---- | -------- | ------------- | ---------------------- | --- | ----------- | --- |
|            |                |               |               |      | egories: | videoquality, | text-videoconsistency, |     | andsubject- |     |
erenceimages,wemixedtheaforementionedreferenceim-
|     |     |     |     |     | video consistency. |     | First, | the visualization | of  | video qual- |
| --- | --- | --- | --- | --- | ------------------ | --- | ------ | ----------------- | --- | ----------- |
agesandrewrotethetextpromptstoobtainatestsetof50
|     |     |     |     |     | ity is shown | in the | radar chart | on the | left side | of Figure 6. |
| --- | --- | --- | --- | --- | ------------ | ------ | ----------- | ------ | --------- | ------------ |
groups. Additionally, consideringtheuniquevalueofpor- WeselectedsixmetricsprovidedbyVBench[24]fortest-
traitscenarios,wecollectedanadditional50portraitrefer-
|              |           |                  |              |       | ing and | supplemented        | them | with four | inner model    | scores  |
| ------------ | --------- | ---------------- | ------------ | ----- | ------- | ------------------- | ---- | --------- | -------------- | ------- |
| ence images, | including | both celebrities | and ordinary | indi- |         |                     |      |           |                |         |
|              |           |                  |              |       | such as | structure breakdown |      | score.    | For text-video | consis- |
viduals,forindependentevaluationofIDconsistency. tency,weusedViCLIP[57]todirectlycalculatethecosine
For the S2V task, the existing available state-of-the- similarityscorebetweenthetextandthevideo. Forsingle
art (SOTA) methods are closed-source commercial tools. subjectconsistency,weuniformlysampled10framesfrom
Therefore, we evaluated and compared the latest capabil- eachvideoandcalculatedtheCLIP[7]andDINO[38]fea-
14957

IdentityConsistency PromptFollowing SubjectConsistency PromptFollowing VideoQuality
| Methods |     |     |     |     |     |     |     | Methods |     |     |     |     |     |
| ------- | --- | --- | --- | --- | --- | --- | --- | ------- | --- | --- | --- | --- | --- |
FaceSim-Arc↑ FaceSim-Cur↑ FaceSim-glink↑ ViCLIP-T↑ CLIP-I↑ DINO-I↑ ViCLIP-T↑ Aesscore↑ Clarityscore↑
ConsisID 0.538 0.417 0.470 21.76 w/oCLIP 0.693 0.519 23.63 62.03 71.40
Hailuo-ID 0.542 0.504 0.557 23.31 w/oVAE 0.512 0.302 22.79 48.82 70.76
| Phantom-ID |     | 0.581 | 0.529 |     | 0.590 | 24.12 |     |       |             |       |     |       |       |
| ---------- | --- | ----- | ----- | --- | ----- | ----- | --- | ----- | ----------- | ----- | --- | ----- | ----- |
|            |     |       |       |     |       |       |     | w/All | 0.714 0.523 | 23.40 |     | 64.32 | 71.72 |
Table1. Comparisonofdifferentmethodsbasedonidentitycon- Table3.TheablationexperimentresultsofVAEandCLIP.
sistencyandpromptfollowing
| Methods    |         |         | SubjectConsistency |             |       | PromptFollowing |     |     |     |     |     |     |     |
| ---------- | ------- | ------- | ------------------ | ----------- | ----- | --------------- | --- | --- | --- | --- | --- | --- | --- |
|            | CLIP-I↑ | DINO-I↑ | CLIP-I-Seg↑        | DINO-I-Seg↑ |       | ViCLIP-T↑       |     |     |     |     |     |     |     |
| Vidu2.0    | 0.706   | 0.511   | 0.724              |             | 0.544 | 22.78           |     |     |     |     |     |     |     |
| Pika2.1    | 0.697   | 0.498   | 0.712              |             | 0.534 | 23.05           |     |     |     |     |     |     |     |
| Kling1.6   | 0.732   | 0.554   | 0.715              |             | 0.569 | 21.62           |     |     |     |     |     |     |     |
| Phantom-IP | 0.714   | 0.523   | 0.731              |             | 0.538 | 23.41           |     |     |     |     |     |     |     |
Table2.Comparisonofdifferentmethodsbasedonsinglesubject
consistencyandpromptfollowing.Boldfaceindicatesthehighest
scoresineachcolumn,andunderlineindicatesthesecond-highest Reference w/oVAE w/oCLIP w/ All
scores.
Figure8.QualitativelydisplaytheablationofVAEandCLIP.
| ture Direction |     | Scores | with the | reference | image. | Addition- |     |     |     |     |     |     |     |
| -------------- | --- | ------ | -------- | --------- | ------ | --------- | --- | --- | --- | --- | --- | --- | --- |
ally, we used grounded-sam to segment the subject part of of video generation for facial ID preservation. The open-
thevideoandcalculatetheCLIPandDINOscores(exclud- sourcemethodConsisID[62]tendstoexhibitmotionblur,
ingscenegraphs). ForIDconsistency,weusedthreefacial and has weak text response. Hailuo [35] excels in visual
recognitionmodelstomeasuresimilarity[8,22]. aesthetics, but there is some loss in facial similarity. Our
The video quality evaluation results, shown on the left results are balanced across all dimensions, with particular
side of Figure 6, indicate that Phantom performs slightly advantageinIDconsistency. Morequalitativeanalysesare
worse [24], while excelling in other metrics. As shown in presentedinsupplementarymaterials.
Table1and2,Phantomleadsinoverallmetricsforsubject
4.4.Ablationstudy
| consistency       | (Identity |       | Consistency) | and | prompt  | following. |       |                           |     |                            |     |     |     |
| ----------------- | --------- | ----- | ------------ | --- | ------- | ---------- | ----- | ------------------------- | --- | -------------------------- | --- | --- | --- |
| For multi-subject |           | video | generation,  | due | to high | error      | rates |                           |     |                            |     |     |     |
|                   |           |       |              |     |         |            |       | Selectionofvisualencoder. |     | Duetodifferencesintraining |     |     |     |
inautomatedsubjectdetectionandmatching,weconducted
methods,CLIPalignsimage-textpairsandtendstoextract
auserstudy. Wesurveyed20users,whoratedthemethods semantic information, while VAE aims for lossless recon-
| onascaleof1to3(1: |     |     | unusable,2: | usable,3: |     | satisfactory). |     |           |                |          |              |     |          |
| ----------------- | --- | --- | ----------- | --------- | --- | -------------- | --- | --------- | -------------- | -------- | ------------ | --- | -------- |
|                   |     |     |             |           |     |                |     | struction | and focuses on | detailed | information. |     | As shown |
Theevaluationresults,displayedinthebarchartontheright in Figure 8, faces generated using only CLIP features are
sideofFigure6,showthatPhantom’smulti-subjectperfor-
|       |               |     |               |     |            |      |      | smoother | and more refined | but | show | decreased | similarity. |
| ----- | ------------- | --- | ------------- | --- | ---------- | ---- | ---- | -------- | ---------------- | --- | ---- | --------- | ----------- |
| mance | is comparable |     | to commercial |     | solutions, | with | some |          |                  |     |      |           |             |
Incontrast,facesgeneratedusingVAEfeaturesaresharper
advantagesinsubjectconsistency. but may amplify undesirable details, making them contain
|     |     |     |     |     |     |     |     | more artifacts. | In general | object | scenarios, |     | CLIP is inade- |
| --- | --- | --- | --- | --- | --- | --- | --- | --------------- | ---------- | ------ | ---------- | --- | -------------- |
4.3.Qualitativeresults
quateatreproducingdetailsliketextandpatterns,thuspri-
| We present | the | comparison | results | of  | several | typical | cases |     |     |     |     |     |     |
| ---------- | --- | ---------- | ------- | --- | ------- | ------- | ----- | --- | --- | --- | --- | --- | --- |
marilyservingtosupplementVAE’shigh-levelinformation.
in Figure 7. Each generated video is displayed with four Quantitative results in Table 3 show that combining VAE
evenlysampled frames, includingthe firstandlast frames. andCLIPfeatures ismoreadvantageous. Additionalabla-
ThefirsttworowsofFigure7respectivelyshowtheresults
tionstudiesaregiveninsupplementarymaterials.
| of generating |           | single- | and multiple | subject |         | consistency. | It  |     |     |     |     |     |     |
| ------------- | --------- | ------- | ------------ | ------- | ------- | ------------ | --- | --- | --- | --- | --- | --- | --- |
| can be        | seen that | Vidu    | [54] and     | Phantom | exhibit | balanced     |     |     |     |     |     |     |     |
5.Conclusion
| performance |     | in subject | consistency, | visual | effect, | and | text |     |     |     |     |     |     |
| ----------- | --- | ---------- | ------------ | ------ | ------- | --- | ---- | --- | --- | --- | --- | --- | --- |
response. Pika[40]performspoorlyinsubjectconsistency. We propose Phantom, a method for subject-consistent
Kling [27] has a notable issue: some cases exhibit char- video generation that achieves cross-modal alignment
acteristics analogous to I2V approaches. For instance, the through text-image-video triplet learning. By redesigning
firstframeofcharactervideosalmostmatchestheinputref- thejointtext-imageinjectionmechanismandleveragingdy-
erence image, leading to low success rates in virtual try- namicfeatureintegration, Phantomdemonstratescompeti-
on scenarios. Additionally, the laptop case shows that the tiveperformanceinunifiedsingle/multi-subjectgeneration
comparedmethodstendtocausedeformationsinrigidbody andfacialIDpreservationtasks,outperformingcommercial
movements. The last row of Figure 7 shows the results solutionsinquantitativeevaluations.
14958

References In Forty-first International Conference on Machine Learn-
|                        |                 |        |               |            |             |                | ing,2024.                      |            | 2,3,6        |         |                              |               |            |            |
| ---------------------- | --------------- | ------ | ------------- | ---------- | ----------- | -------------- | ------------------------------ | ---------- | ------------ | ------- | ---------------------------- | ------------- | ---------- | ---------- |
| [1] ShuaiBai,          | KeqinChen,      |        | Xuejing       | Liu,       | JialinWang, | Wenbin         |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | [12] Rinon                     | Gal,       | Yuval        | Alaluf, | Yuval                        | Atzmon,       |            | Or Patash- |
| Ge, Sibo               | Song,           | Kai    | Dang,         | Peng Wang, | Shijie      | Wang, Jun      |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | nik,                           | Amit       | H Bermano,   |         | Gal Chechik,                 |               | and Daniel | Cohen-     |
| Tang,                  | Humen           | Zhong, | Yuanzhi       | Zhu,       | Mingkun     | Yang, Zhao-    |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | Or.                            | An image   | is           | worth   | one word:                    | Personalizing |            | text-to-   |
| hai Li,                | Jianqiang       | Wan,   | Pengfei       | Wang,      | Wei         | Ding, Zheren   |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | image                          | generation |              | using   | textual                      | inversion.    | arXiv      | preprint   |
| Fu, Yiheng             | Xu,             | Jiabo  | Ye, Xi        | Zhang,     | Tianbao     | Xie, Zesen     |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | arXiv:2208.01618,2022.         |            |              |         | 3                            |               |            |            |
| Cheng,                 | Hang            | Zhang, | Zhibo         | Yang,      | Haiyang     | Xu, and Jun-   |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | [13] Yuwei                     | Guo,       | Ceyuan       | Yang,   | Anyi                         | Rao,          | Zhengyang  | Liang,     |
| yang                   | Lin. Qwen2.5-vl |        | technical     |            | report.     | arXiv preprint |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | Yaohui                         | Wang,      | Yu           | Qiao,   | Maneesh                      | Agrawala,     |            | Dahua Lin, |
| arXiv:2502.13923,2025. |                 |        | 4,13          |            |             |                |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | andBoDai.                      |            | Animatediff: |         | Animateyourpersonalizedtext- |               |            |            |
| [2] Andreas            | Blattmann,      |        | Tim Dockhorn, |            | Sumith      | Kulal, Daniel  |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | to-image                       | diffusion  |              | models  | without                      | specific      | tuning.    | arXiv      |
| Mendelevitch,          |                 | Maciej | Kilian,       | Dominik    | Lorenz,     | Yam Levi,      |                                |            |              |         |                              |               |            |            |
|                        |                 |        |               |            |             |                | preprintarXiv:2307.04725,2023. |            |              |         |                              | 3             |            |            |
ZionEnglish,VikramVoleti,AdamLetts,etal.Stablevideo
[14] ZinanGuo,YanzeWu,ZhuoweiChen,LangChen,andQian
| diffusion:     | Scaling                             | latent     | video | diffusion |       | models to large |                    |        |      |                                     |     |                  |     |          |
| -------------- | ----------------------------------- | ---------- | ----- | --------- | ----- | --------------- | ------------------ | ------ | ---- | ----------------------------------- | --- | ---------------- | --- | -------- |
|                |                                     |            |       |           |       |                 | He.                | Pulid: | Pure | and lightning                       |     | id customization |     | via con- |
| datasets.      | arXivpreprintarXiv:2311.15127,2023. |            |       |           |       | 1,3             |                    |        |      |                                     |     |                  |     |          |
|                |                                     |            |       |           |       |                 | trastivealignment. |        |      | arXivpreprintarXiv:2404.16022,2024. |     |                  |     |          |
| [3] Tsai-Shien | Chen,                               | Aliaksandr |       | Siarohin, | Willi | Menapace,       |                    |        |      |                                     |     |                  |     |          |
4,12
| Ekaterina | Deyneka, |     | Hsiang-wei | Chao, | Byung | Eun Jeon, |     |     |     |     |     |     |     |     |
| --------- | -------- | --- | ---------- | ----- | ----- | --------- | --- | --- | --- | --- | --- | --- | --- | --- |
[15] ZhenHan,ZeyinziJiang,YulinPan,JingfengZhang,Chao-
| Yuwei              | Fang, | Hsin-Ying | Lee,       | Jian Ren, | Ming-Hsuan          | Yang, |                                         |     |     |     |     |     |     |          |
| ------------------ | ----- | --------- | ---------- | --------- | ------------------- | ----- | --------------------------------------- | --- | --- | --- | --- | --- | --- | -------- |
|                    |       |           |            |           |                     |       | jieMao,ChenweiXie,YuLiu,andJingrenZhou. |     |     |     |     |     |     | Ace:All- |
| andSergeyTulyakov. |       |           | Panda-70m: |           | Captioning70mvideos |       |                                         |     |     |     |     |     |     |          |
roundcreatorandeditorfollowinginstructionsviadiffusion
| with | multiple | cross-modality |     | teachers. | In  | Proceedings of |     |     |     |     |     |     |     |     |
| ---- | -------- | -------------- | --- | --------- | --- | -------------- | --- | --- | --- | --- | --- | --- | --- | --- |
theIEEE/CVFConferenceonComputerVisionandPattern transformer. arXivpreprintarXiv:2410.00086,2024. 2,4
[16] XuanhuaHe,QuandeLiu,ShengjuQian,XinWang,TaoHu,
| Recognition,2024. |       | 4          |      |                   |       |            |                                          |     |     |     |     |              |               |           |
| ----------------- | ----- | ---------- | ---- | ----------------- | ----- | ---------- | ---------------------------------------- | --- | --- | --- | --- | ------------ | ------------- | --------- |
|                   |       |            |      |                   |       |            | KeCao,KeyuYan,andJieZhang.               |     |     |     |     | Id-animator: |               | Zero-shot |
| [4] Tsai-Shien    | Chen, | Aliaksandr |      | Siarohin,         | Willi | Menapace,  |                                          |     |     |     |     |              |               |           |
|                   |       |            |      |                   |       |            | identity-preservinghumanvideogeneration. |     |     |     |     |              | arXivpreprint |           |
| Yuwei             | Fang, | Kwot Sin   | Lee, | Ivan Skorokhodov, |       | Kfir Aber- |                                          |     |     |     |     |              |               |           |
man,Jun-YanZhu,Ming-HsuanYang,andSergeyTulyakov. arXiv:2404.15275,2024. 2,3,4
Multi-subject open-set personalization in video generation. [17] Jonathan Ho and Tim Salimans. Classifier-free diffusion
|                                     |     |     |     |     |           |     | guidance. |     | arXivpreprintarXiv:2207.12598,2022. |     |     |     |     | 6   |
| ----------------------------------- | --- | --- | --- | --- | --------- | --- | --------- | --- | ----------------------------------- | --- | --- | --- | --- | --- |
| arXivpreprintarXiv:2501.06187,2025. |     |     |     |     | 1,2,3,4,5 |     |           |     |                                     |     |     |     |     |     |
[5] Xi Chen, Zhifei Zhang, He Zhang, Yuqian Zhou, Soo Ye [18] JonathanHo,AjayJain,andPieterAbbeel. Denoisingdif-
Kim, QingLiu, YijunLi, JianmingZhang, NanxuanZhao, fusionprobabilisticmodels. Advancesinneuralinformation
YilinWang,etal. Unireal: Universalimagegenerationand processingsystems,33:6840–6851,2020. 1
|         |              |     |            |           |     |                | [19] Edward | J   | Hu, Yelong | Shen, | Phillip | Wallis, | Zeyuan | Allen- |
| ------- | ------------ | --- | ---------- | --------- | --- | -------------- | ----------- | --- | ---------- | ----- | ------- | ------- | ------ | ------ |
| editing | via learning |     | real-world | dynamics. |     | arXiv preprint |             |     |            |       |         |         |        |        |
arXiv:2412.07774,2024. 2,4,5 Zhu,YuanzhiLi,SheanWang,LuWang,andWeizhuChen.
[6] ZhuoweiChen,ShanchengFang,WeiLiu,QianHe,Mengqi Lora: Low-rankadaptationoflargelanguagemodels. arXiv
Huang, andZhendongMao. Dreamidentity: Enhanceded- preprintarXiv:2106.09685,2021. 3
|           |               |     |               |           |     |               | [20] Lianghua |     | Huang, | Wei Wang, |     | Zhi-Fan | Wu, | Yupeng Shi, |
| --------- | ------------- | --- | ------------- | --------- | --- | ------------- | ------------- | --- | ------ | --------- | --- | ------- | --- | ----------- |
| itability | for efficient |     | face-identity | preserved |     | image genera- |               |     |        |           |     |         |     |             |
tion. In Proceedings of the AAAI Conference on Artificial HuanzhangDou,ChenLiang,YutongFeng,YuLiu,andJin-
Intelligence,pages1281–1289,2024. 4 grenZhou. In-contextlorafordiffusiontransformers. arXiv
[7] MehdiCherti,RomainBeaumont,RossWightman,Mitchell preprintarXiv:2410.23775,2024. 2,3
Wortsman,GabrielIlharco,CadeGordon,ChristophSchuh- [21] Mengqi Huang, Zhendong Mao, Mingcong Liu, Qian He,
mann,LudwigSchmidt,andJeniaJitsev.Reproduciblescal- and Yongdong Zhang. Realcustom: Narrowing real text
ing laws for contrastive language-image learning. In Pro- word for real-time open-domain text-to-image customiza-
ceedingsoftheIEEE/CVFConferenceonComputerVision tion. InProceedingsoftheIEEE/CVFConferenceonCom-
andPatternRecognition,pages2818–2829,2023. 4,7 puter Vision and Pattern Recognition, pages 7476–7485,
|              |       |     |      |         |      |              | 2024. | 2,12 |     |     |     |     |     |     |
| ------------ | ----- | --- | ---- | ------- | ---- | ------------ | ----- | ---- | --- | --- | --- | --- | --- | --- |
| [8] Jiankang | Deng, | Jia | Guo, | Niannan | Xue, | and Stefanos |       |      |     |     |     |     |     |     |
Zafeiriou. Arcface: Additive angular margin loss for deep [22] Yuge Huang, Yuhan Wang, Ying Tai, Xiaoming Liu,
face recognition. In Proceedings of the IEEE/CVF con- Pengcheng Shen, Shaoxin Li, Jilin Li, and Feiyue Huang.
ference on computer vision and pattern recognition, pages Curricularface: adaptive curriculum learning loss for deep
4690–4699,2019. 8,13 face recognition. In proceedings of the IEEE/CVF con-
[9] dreamina. Generateimageandvideocapabilities. https: ference on computer vision and pattern recognition, pages
| //dreamina.capcut.com/,2024. |     |     |     |     | 12  |     | 5901–5910,2020. |     |     | 8   |     |     |     |     |
| ---------------------------- | --- | --- | --- | --- | --- | --- | --------------- | --- | --- | --- | --- | --- | --- | --- |
[10] PatrickEsser,RobinRombach,andBjornOmmer. Taming [23] Yuzhou Huang, Ziyang Yuan, Quande Liu, Qiulin Wang,
transformers for high-resolution image synthesis. In Pro- XintaoWang,RuimaoZhang,PengfeiWan,DiZhang,and
ceedings of the IEEE/CVF conference on computer vision Kun Gai. Conceptmaster: Multi-concept video customiza-
andpatternrecognition,pages12873–12883,2021. 3,5 tionondiffusiontransformermodelswithouttest-timetun-
[11] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim ing. arXivpreprintarXiv:2501.04698,2025. 1,2,3,4,5
Entezari, Jonas Mu¨ller, Harry Saini, Yam Levi, Dominik [24] ZiqiHuang,FanZhang,XiaojieXu,YinanHe,JiashuoYu,
Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling recti- ZiyueDong,QianliMa,NattapolChanpaisit,ChenyangSi,
fied flow transformers for high-resolution image synthesis. Yuming Jiang, et al. Vbench++: Comprehensive and ver-
14959

satile benchmark suite for video generative models. arXiv mediafoundationmodels.arXivpreprintarXiv:2410.13720,
| preprintarXiv:2411.13503,2024. |                   |         | 7,8   |       |         | 2024.     | 1,3,4    |      |      |            |          |        |
| ------------------------------ | ----------------- | ------- | ----- | ----- | ------- | --------- | -------- | ---- | ---- | ---------- | -------- | ------ |
| [25] Tanuj                     | Jain, Christopher | Lennan, | Zubin | John, | and Dat |           |          |      |      |            |          |        |
|                                |                   |         |       |       |         | [42] Alec | Radford, | Jong | Wook | Kim, Chris | Hallacy, | Aditya |
https://github.com/idealo/
Tran. Imagededup. Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
imagededup,2019. 13 AmandaAskell,PamelaMishkin,JackClark,etal.Learning
[26] Yuming Jiang, Tianxing Wu, Shuai Yang, Chenyang Si, transferable visual models from natural language supervi-
Dahua Lin, Yu Qiao, Chen Change Loy, and Ziwei Liu. sion.InInternationalconferenceonmachinelearning,pages
| Videobooth: | Diffusion-based | video | generation | with | image |                      |     |     |     |     |     |     |
| ----------- | --------------- | ----- | ---------- | ---- | ----- | -------------------- | --- | --- | --- | --- | --- | --- |
|             |                 |       |            |      |       | 8748–8763.PMLR,2021. |     |     | 5   |     |     |     |
prompts. In Proceedings of the IEEE/CVF Conference [43] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
on Computer Vision and Pattern Recognition, pages 6689– Patrick Esser, and Bjo¨rn Ommer. High-resolution image
6700,2024. 1 synthesis with latent diffusion models. In Proceedings of
| [27] keling. | Image to video | elements | feature. |     | https: |     |          |            |     |          |        |             |
| ------------ | -------------- | -------- | -------- | --- | ------ | --- | -------- | ---------- | --- | -------- | ------ | ----------- |
|              |                |          |          |     |        | the | IEEE/CVF | conference | on  | computer | vision | and pattern |
//klingai.com/image-to-video/multi-id/
|     |     |     |     |     |     | recognition,pages10684–10695,2022. |     |     |     |     | 3   |     |
| --- | --- | --- | --- | --- | --- | ---------------------------------- | --- | --- | --- | --- | --- | --- |
new/,2024. 3,4,7,8,14 [44] Olaf Ronneberger, Philipp Fischer, and Thomas Brox. U-
[28] WeijieKong,QiTian,ZijianZhang,RoxMin,ZuozhuoDai, net: Convolutionalnetworksforbiomedicalimagesegmen-
JinZhou,JiangfengXiong,XinLi,BoWu,JianweiZhang,
|     |     |     |     |     |     | tation. | InMedicalimagecomputingandcomputer-assisted |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | ------- | ------------------------------------------- | --- | --- | --- | --- | --- |
etal.Hunyuanvideo:Asystematicframeworkforlargevideo
|                   |                                     |     |     |     |     | intervention–MICCAI2015: |     |     | 18thinternationalconference, |     |     |     |
| ----------------- | ----------------------------------- | --- | --- | --- | --- | ------------------------ | --- | --- | ---------------------------- | --- | --- | --- |
| generativemodels. | arXivpreprintarXiv:2412.03603,2024. |     |     |     |     |                          |     |     |                              |     |     |     |
Munich,Germany,October5-9,2015,proceedings,partIII
| 1,3                          |              |                           |     |        |         | 18,pages234–241.Springer,2015.    |               |          |           | 3      |             |                |
| ---------------------------- | ------------ | ------------------------- | --- | ------ | ------- | --------------------------------- | ------------- | -------- | --------- | ------ | ----------- | -------------- |
| [29] Black                   | Forest Labs. | Flux. https://github.com/ |     |        |         |                                   |               |          |           |        |             |                |
|                              |              |                           |     |        |         | [45] Nataniel                     | Ruiz,         | Yuanzhen | Li,       | Varun  | Jampani,    | Yael Pritch,   |
| black-forest-labs/flux,2024. |              |                           | 2   |        |         |                                   |               |          |           |        |             |                |
|                              |              |                           |     |        |         | MichaelRubinstein,andKfirAberman. |               |          |           |        | Dreambooth: | Fine           |
| [30] Feng                    | Liang, Haoyu | Ma, Zecheng               | He, | Tingbo | Hou, Ji |                                   |               |          |           |        |             |                |
|                              |              |                           |     |        |         | tuning                            | text-to-image |          | diffusion | models | for         | subject-driven |
Hou,KunpengLi,XiaoliangDai,FelixJuefei-Xu,Samaneh generation. In Proceedings of the IEEE/CVF conference
Azadi, Animesh Sinha, et al. Movie weaver: Tuning-free on computer vision and pattern recognition, pages 22500–
multi-conceptvideopersonalizationwithanchoredprompts.
|                                     |     |     |       |     |     | 22510,2023. |       | 2,3      |                 |     |             |           |
| ----------------------------------- | --- | --- | ----- | --- | --- | ----------- | ----- | -------- | --------------- | --- | ----------- | --------- |
| arXivpreprintarXiv:2502.07802,2025. |     |     | 2,3,4 |     |     |             |       |          |                 |     |             |           |
|                                     |     |     |       |     |     | [46] Viraj  | Shah, | Nataniel | Ruiz, Forrester |     | Cole, Erika | Lu, Svet- |
[31] ShanchuanLin,XinXia,YuxiRen,CeyuanYang,Xuefeng
|     |     |     |     |     |     | lana | Lazebnik, | Yuanzhen | Li, | and Varun | Jampani. | Ziplora: |
| --- | --- | --- | --- | --- | --- | ---- | --------- | -------- | --- | --------- | -------- | -------- |
Xiao, andLuJiang. Diffusionadversarialpost-trainingfor Any subject in any style by effectively merging loras. In
one-stepvideogeneration.arXivpreprintarXiv:2501.08316,
EuropeanConferenceonComputerVision,pages422–438.
| 2025. | 3,5,6 |     |     |     |     |                |     |     |     |     |     |     |
| ----- | ----- | --- | --- | --- | --- | -------------- | --- | --- | --- | --- | --- | --- |
|       |       |     |     |     |     | Springer,2024. |     | 3   |     |     |     |     |
[32] YaronLipman,RickyTQChen,HeliBen-Hamu,Maximil-
|     |     |     |     |     |     | [47] Shihao | Shao | and | Qinghua | Cui. | 1st | place solution |
| --- | --- | --- | --- | --- | --- | ----------- | ---- | --- | ------- | ---- | --- | -------------- |
ianNickel,andMattLe.Flowmatchingforgenerativemod-
|     |     |     |     |     |     | in  | google | universal | images | embedding. |     | arXiv preprint |
| --- | --- | --- | --- | --- | --- | --- | ------ | --------- | ------ | ---------- | --- | -------------- |
arXivpreprintarXiv:2210.02747,2022.
| eling.        |               |       |           | 6    |      |                                                      |     |     |     |     |     |     |
| ------------- | ------------- | ----- | --------- | ---- | ---- | ---------------------------------------------------- | --- | --- | --- | --- | --- | --- |
|               |               |       |           |      |      | arXiv:2210.08473,2022.                               |     |     | 5   |     |     |     |
| [33] Xingchao | Liu, Chengyue | Gong, | and Qiang | Liu. | Flow |                                                      |     |     |     |     |     |     |
|               |               |       |           |      |      | [48] UrielSinger,AdamPolyak,ThomasHayes,XiYin,JieAn, |     |     |     |     |     |     |
straightandfast:Learningtogenerateandtransferdatawith
|                |                                     |     |     |     |     | Songyang   |     | Zhang, Qiyuan | Hu,           | Harry                   | Yang, | Oron Ashual, |
| -------------- | ----------------------------------- | --- | --- | --- | --- | ---------- | --- | ------------- | ------------- | ----------------------- | ----- | ------------ |
| rectifiedflow. | arXivpreprintarXiv:2209.03003,2022. |     |     |     | 6   |            |     |               |               |                         |       |              |
|                |                                     |     |     |     |     | OranGafni, |     | etal.         | Make-a-video: | Text-to-videogeneration |       |              |
[34] PengqiLu.Qwen2vl-flux:Unifyingimageandtextguidance
|                                      |               |                       |     |           |     | without      | text-video |          | data. arXiv | preprint | arXiv:2209.14792, |          |
| ------------------------------------ | ------------- | --------------------- | --- | --------- | --- | ------------ | ---------- | -------- | ----------- | -------- | ----------------- | -------- |
| forcontrollableimagegeneration,2024. |               |                       | 4   |           |     |              |            |          |             |          |                   |          |
|                                      |               |                       |     |           |     | 2022.        | 3          |          |             |          |                   |          |
| [35] MiniMax.                        | Hailuos2v-01. | https://www.minimaxi. |     |           |     |              |            |          |             |          |                   |          |
|                                      |               |                       |     |           |     | [49] Jianlin | Su,        | Murtadha | Ahmed,      | Yu Lu,   | Shengfeng         | Pan, Wen |
| com/en/news/s2v-01-release/,2024.    |               |                       |     | 1,3,4,7,8 |     |              |            |          |             |          |                   |          |
[36] OpenAI. Sora. https://openai.com/, 2023. Ac- Bo,andYunfengLiu.Roformer:Enhancedtransformerwith
cessed:February10,20245. 1 rotary position embedding. Neurocomputing, 568:127063,
|                   |                |           |               |     |     | 2024.       | 3     |       |       |           |           |       |
| ----------------- | -------------- | --------- | ------------- | --- | --- | ----------- | ----- | ----- | ----- | --------- | --------- | ----- |
| [37] OpenAI.      | Chatgpt (gpt-4 | version). | https://chat. |     |     |             |       |       |       |           |           |       |
|                   |                |           |               |     |     | [50] Gemini | Team, | Rohan | Anil, | Sebastian | Borgeaud, | Jean- |
| openai.com/,2024. |                | 1,4,13    |               |     |     |             |       |       |       |           |           |       |
[38] Maxime Oquab, Timothe´e Darcet, The´o Moutakanni, Huy BaptisteAlayrac,JiahuiYu,RaduSoricut,JohanSchalkwyk,
Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, AndrewMDai,AnjaHauth,KatieMillican,etal.Gemini:a
|     |     |     |     |     |     | familyofhighlycapablemultimodalmodels. |     |     |     |     |     | arXivpreprint |
| --- | --- | --- | --- | --- | --- | -------------------------------------- | --- | --- | --- | --- | --- | ------------- |
DanielHaziza,FranciscoMassa,AlaaeldinEl-Nouby,etal.
|     |     |     |     |     |     | arXiv:2312.11805,2023. |     |     | 4   |     |     |     |
| --- | --- | --- | --- | --- | --- | ---------------------- | --- | --- | --- | --- | --- | --- |
Dinov2:Learningrobustvisualfeatureswithoutsupervision.
arXivpreprintarXiv:2304.07193,2023. 4,7 [51] PySceneDetect Development Team. Pyscenedetect: An
[39] WilliamPeeblesandSainingXie. Scalablediffusionmodels open-sourcevideoscenedetectiontool. https://www.
with transformers. In Proceedings of the IEEE/CVF Inter- scenedetect.com/,2024. 4
nationalConferenceonComputerVision,pages4195–4205, [52] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier
2023. 1,3 Martinet,Marie-AnneLachaux,Timothe´eLacroix,Baptiste
[40] Pika. Pikascenes. https://pika.art/ Rozie`re, Naman Goyal, Eric Hambro, Faisal Azhar, et al.
ingredients/,2024. 3,4,7,8,14 Llama: Open and efficient foundation language models.
[41] AdamPolyak,AmitZohar,AndrewBrown,AndrosTjandra, arXivpreprintarXiv:2302.13971,2023. 1
AnimeshSinha,AnnLee,ApoorvVyas,BowenShi,Chih- [53] AshishVaswani,NoamShazeer,NikiParmar,JakobUszko-
Yao Ma, Ching-Yao Chuang, et al. Movie gen: A cast of reit,LlionJones,AidanNGomez,ŁukaszKaiser,andIllia
14960

Polosukhin. Attentionisallyouneed. Advancesinneural
informationprocessingsystems,30,2017. 5
[54] Vidu. Referencetovideo. https://www.vidu.com/,
2024. 3,4,7,8,14
[55] Jianyi Wang, Zhijie Lin, Meng Wei, Yang Zhao, Ceyuan
Yang,ChenChangeLoy,andLuJiang. Seedvr:Seedingin-
finityindiffusiontransformertowardsgenericvideorestora-
tion. arXivpreprintarXiv:2501.01320,2025. 3,5,6
[56] Qixun Wang, Xu Bai, Haofan Wang, Zekui Qin, Anthony
Chen,HuaxiaLi,XuTang,andYaoHu.Instantid:Zero-shot
identity-preserving generation in seconds. arXiv preprint
arXiv:2401.07519,2024. 4
[57] Yi Wang, Kunchang Li, Yizhuo Li, Yinan He, Bingkun
Huang,ZhiyuZhao,HongjieZhang,JilanXu,YiLiu,Zun
Wang, SenXing, GuoChen, JuntingPan, JiashuoYu, Yali
Wang, Limin Wang, and Yu Qiao. Internvideo: General
video foundation models via generative and discriminative
learning. arXivpreprintarXiv:2212.03191,2022. 7
[58] ShitaoXiao,YuezeWang,JunjieZhou,HuayingYuan,Xin-
grun Xing, Ruiran Yan, Shuting Wang, Tiejun Huang, and
Zheng Liu. Omnigen: Unified image generation. arXiv
preprintarXiv:2409.11340,2024. 2,4,5
[59] AnYang,BaosongYang,BeichenZhang,BinyuanHui,Bo
Zheng,BowenYu,ChengyuanLi,DayihengLiu,FeiHuang,
HaoranWei,etal.Qwen2.5technicalreport.arXivpreprint
arXiv:2412.15115,2024. 1,5
[60] ZhuoyiYang,JiayanTeng,WendiZheng,MingDing,Shiyu
Huang, Jiazheng Xu, Yuanming Yang, Wenyi Hong, Xiao-
hanZhang, GuanyuFeng, etal. Cogvideox: Text-to-video
diffusionmodelswithanexperttransformer. arXivpreprint
arXiv:2408.06072,2024. 1,3,5
[61] HuYe,JunZhang,SiboLiu,XiaoHan,andWeiYang. Ip-
adapter: Textcompatibleimagepromptadapterfortext-to-
imagediffusionmodels. arXivpreprintarXiv:2308.06721,
2023. 2,4
[62] ShenghaiYuan, JinfaHuang, XianyiHe, YunyuanGe, Yu-
jun Shi, Liuhan Chen, Jiebo Luo, and Li Yuan. Identity-
preservingtext-to-videogenerationbyfrequencydecompo-
sition. arXiv preprint arXiv:2411.17440, 2024. 2, 3, 4, 7,
8
[63] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and
LucasBeyer. Sigmoidlossforlanguageimagepre-training.
In Proceedings of the IEEE/CVF International Conference
onComputerVision,pages11975–11986,2023. 3,5
[64] ZangweiZheng,XiangyuPeng,TianjiYang,ChenhuiShen,
ShengguiLi,HongxinLiu,YukunZhou,TianyiLi,andYang
You. Open-sora: Democratizingefficientvideoproduction
forall. arXivpreprintarXiv:2412.20404,2024. 1
[65] WentaoZhu,YufangHuang,XiufengXie,WenxianLiu,Jin-
canDeng,DebingZhang,ZhangyangWang,andJiLiu.Au-
toshot:Ashortvideodatasetandstate-of-the-artshotbound-
arydetection. InProceedingsoftheIEEE/CVFConference
on Computer Vision and Pattern Recognition, pages 2238–
2247,2023. 4
14961