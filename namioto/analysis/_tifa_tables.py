# SPDX-License-Identifier: MIT
"""Toneless syllable-to-phone tables and phone IDs for OpenVPI TiFA 1.0 (Mandarin and Cantonese).

Tables originate from OpenVPI's TIFA 1.0 (`ds-zh-pinyin-lite.txt`, `jyutping_dict.txt` and
`vocabulary.json` symbol IDs) as packaged by `thedavidweng/openkara` (`internal/align/dict/`,
commit 97e05f69ededfd0b2d1f9819c646298b78acb3ee), MIT license included below as `MIT_LICENSE`.
"""

MIT_LICENSE = """MIT License

Copyright (c) 2026 Team OpenVPI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

PHONES_TXT = """zh/um	80
yue/aa	85
yue/aai	86
yue/aak	87
yue/aam	88
yue/aan	89
yue/aang	90
yue/aap	91
yue/aat	92
yue/aau	93
yue/ai	94
yue/ak	95
yue/am	96
yue/an	97
yue/ang	98
yue/ap	99
yue/at	100
yue/au	101
yue/b	102
yue/c	103
yue/d	104
yue/e	105
yue/ei	106
yue/ek	107
yue/eng	108
yue/eoi	109
yue/eon	110
yue/eot	111
yue/f	112
yue/g	113
yue/gw	114
yue/h	115
yue/i	116
yue/ik	117
yue/im	118
yue/in	119
yue/ing	120
yue/ip	121
yue/it	122
yue/iu	123
yue/j	124
yue/k	125
yue/kw	126
yue/l	127
yue/m	128
yue/n	129
yue/ng	130
yue/o	131
yue/oe	132
yue/oek	133
yue/oeng	134
yue/oi	135
yue/ok	136
yue/on	137
yue/ong	138
yue/ot	139
yue/ou	140
yue/p	141
yue/s	142
yue/t	143
yue/u	144
yue/ui	145
yue/uk	146
yue/un	147
yue/ung	148
yue/ut	149
yue/w	150
yue/yu	151
yue/yun	152
yue/yut	153
yue/z	154
zh/a	155
zh/ai	156
zh/an	157
zh/ang	158
zh/ao	159
zh/b	160
zh/c	161
zh/ch	162
zh/d	163
zh/e	164
zh/ei	165
zh/en	166
zh/eng	167
zh/er	168
zh/f	169
zh/g	170
zh/h	171
zh/i	172
zh/i0	173
zh/ia	174
zh/iai	175
zh/ian	176
zh/iang	177
zh/iao	178
zh/ie	179
zh/in	180
zh/ing	181
zh/io	182
zh/iong	183
zh/ir	184
zh/iu	185
zh/j	186
zh/k	187
zh/l	188
zh/m	189
zh/n	190
zh/o	191
zh/ong	192
zh/ou	193
zh/p	194
zh/q	195
zh/r	196
zh/s	197
zh/sh	198
zh/t	199
zh/u	200
zh/ua	201
zh/uai	202
zh/uan	203
zh/uang	204
zh/ueng	205
zh/ui	206
zh/un	207
zh/uo	208
zh/v	209
zh/van	210
zh/ve	211
zh/vn	212
zh/w	213
zh/x	214
zh/y	215
zh/y0	216
zh/z	217
zh/zh	218
"""

ZH_DICT_TXT = """a	a
ai	ai
an	an
ang	ang
ao	ao
ba	b a
bai	b ai
ban	b an
bang	b ang
bao	b ao
be	b e
bei	b ei
ben	b en
beng	b eng
ber	b er
bi	b i
bia	b ia
bian	b ian
biang	b iang
biao	b iao
bie	b ie
bin	b in
bing	b ing
biong	b iong
biu	b iu
bo	b uo
bong	b ong
bou	b ou
bu	b u
bua	b ua
buai	b uai
buan	b uan
buang	b uang
bui	b ui
bun	b un
bv	b v
bve	b ve
ca	c a
cai	c ai
can	c an
cang	c ang
cao	c ao
ce	c e
cei	c ei
cen	c en
ceng	c eng
cer	c er
cha	ch a
chai	ch ai
chan	ch an
chang	ch ang
chao	ch ao
che	ch e
chei	ch ei
chen	ch en
cheng	ch eng
cher	ch er
chi	ch ir
cho	ch o
chong	ch ong
chou	ch ou
chu	ch u
chua	ch ua
chuai	ch uai
chuan	ch uan
chuang	ch uang
chui	ch ui
chun	ch un
chuo	ch uo
chv	ch v
chyi	ch i
ci	c i0
co	c o
cong	c ong
cou	c ou
cu	c u
cua	c ua
cuai	c uai
cuan	c uan
cuang	c uang
cui	c ui
cun	c un
cuo	c uo
cv	c v
cyi	c i
da	d a
dai	d ai
dan	d an
dang	d ang
dao	d ao
de	d e
dei	d ei
den	d en
deng	d eng
der	d er
di	d i
dia	d ia
dian	d ian
diang	d iang
diao	d iao
die	d ie
din	d in
ding	d ing
diong	d iong
diu	d iu
do	d o
dong	d ong
dou	d ou
du	d u
dua	d ua
duai	d uai
duan	d uan
duang	d uang
dui	d ui
dun	d un
duo	d uo
dv	d v
dve	d ve
e	e
ei	ei
en	en
eng	eng
er	er
fa	f a
fai	f ai
fan	f an
fang	f ang
fao	f ao
fe	f e
fei	f ei
fen	f en
feng	f eng
fer	f er
fi	f i
fia	f ia
fian	f ian
fiang	f iang
fiao	f iao
fie	f ie
fin	f in
fing	f ing
fiong	f iong
fiu	f iu
fo	f uo
fong	f ong
fou	f ou
fu	f u
fua	f ua
fuai	f uai
fuan	f uan
fuang	f uang
fui	f ui
fun	f un
fv	f v
fve	f ve
ga	g a
gai	g ai
gan	g an
gang	g ang
gao	g ao
ge	g e
gei	g ei
gen	g en
geng	g eng
ger	g er
gi	g i
gia	g ia
gian	g ian
giang	g iang
giao	g iao
gie	g ie
gin	g in
ging	g ing
giong	g iong
giu	g iu
go	g o
gong	g ong
gou	g ou
gu	g u
gua	g ua
guai	g uai
guan	g uan
guang	g uang
gui	g ui
gun	g un
guo	g uo
gv	g v
gve	g ve
ha	h a
hai	h ai
han	h an
hang	h ang
hao	h ao
he	h e
hei	h ei
hen	h en
heng	h eng
her	h er
hi	h i
hia	h ia
hian	h ian
hiang	h iang
hiao	h iao
hie	h ie
hin	h in
hing	h ing
hiong	h iong
hiu	h iu
ho	h o
hong	h ong
hou	h ou
hu	h u
hua	h ua
huai	h uai
huan	h uan
huang	h uang
hui	h ui
hun	h un
huo	h uo
hv	h v
hve	h ve
ji	j i
jia	j ia
jian	j ian
jiang	j iang
jiao	j iao
jie	j ie
jin	j in
jing	j ing
jiong	j iong
jiu	j iu
ju	j v
juan	j van
jue	j ve
jun	j vn
ka	k a
kai	k ai
kan	k an
kang	k ang
kao	k ao
ke	k e
kei	k ei
ken	k en
keng	k eng
ker	k er
ki	k i
kia	k ia
kian	k ian
kiang	k iang
kiao	k iao
kie	k ie
kin	k in
king	k ing
kiong	k iong
kiu	k iu
ko	k o
kong	k ong
kou	k ou
ku	k u
kua	k ua
kuai	k uai
kuan	k uan
kuang	k uang
kui	k ui
kun	k un
kuo	k uo
kv	k v
kve	k ve
la	l a
lai	l ai
lan	l an
lang	l ang
lao	l ao
le	l e
lei	l ei
len	l en
leng	l eng
ler	l er
li	l i
lia	l ia
lian	l ian
liang	l iang
liao	l iao
lie	l ie
lin	l in
ling	l ing
liong	l iong
liu	l iu
lo	l o
long	l ong
lou	l ou
lu	l u
lua	l ua
luai	l uai
luan	l uan
luang	l uang
lui	l ui
lun	l un
luo	l uo
lv	l v
lve	l ve
ma	m a
mai	m ai
man	m an
mang	m ang
mao	m ao
me	m e
mei	m ei
men	m en
meng	m eng
mer	m er
mi	m i
mia	m ia
mian	m ian
miang	m iang
miao	m iao
mie	m ie
min	m in
ming	m ing
miong	m iong
miu	m iu
mo	m uo
mong	m ong
mou	m ou
mu	m u
mua	m ua
muai	m uai
muan	m uan
muang	m uang
mui	m ui
mun	m un
mv	m v
mve	m ve
na	n a
nai	n ai
nan	n an
nang	n ang
nao	n ao
ne	n e
nei	n ei
nen	n en
neng	n eng
ner	n er
ni	n i
nia	n ia
nian	n ian
niang	n iang
niao	n iao
nie	n ie
nin	n in
ning	n ing
niong	n iong
niu	n iu
no	n o
nong	n ong
nou	n ou
nu	n u
nua	n ua
nuai	n uai
nuan	n uan
nuang	n uang
nui	n ui
nun	n un
nuo	n uo
nv	n v
nve	n ve
o	o
ong	ong
ou	ou
pa	p a
pai	p ai
pan	p an
pang	p ang
pao	p ao
pe	p e
pei	p ei
pen	p en
peng	p eng
per	p er
pi	p i
pia	p ia
pian	p ian
piang	p iang
piao	p iao
pie	p ie
pin	p in
ping	p ing
piong	p iong
piu	p iu
po	p uo
pong	p ong
pou	p ou
pu	p u
pua	p ua
puai	p uai
puan	p uan
puang	p uang
pui	p ui
pun	p un
pv	p v
pve	p ve
qi	q i
qia	q ia
qian	q ian
qiang	q iang
qiao	q iao
qie	q ie
qin	q in
qing	q ing
qiong	q iong
qiu	q iu
qu	q v
quan	q van
que	q ve
qun	q vn
ra	r a
rai	r ai
ran	r an
rang	r ang
rao	r ao
re	r e
rei	r ei
ren	r en
reng	r eng
rer	r er
ri	r ir
ro	r o
rong	r ong
rou	r ou
ru	r u
rua	r ua
ruai	r uai
ruan	r uan
ruang	r uang
rui	r ui
run	r un
ruo	r uo
rv	r v
ryi	r i
sa	s a
sai	s ai
san	s an
sang	s ang
sao	s ao
se	s e
sei	s ei
sen	s en
seng	s eng
ser	s er
sha	sh a
shai	sh ai
shan	sh an
shang	sh ang
shao	sh ao
she	sh e
shei	sh ei
shen	sh en
sheng	sh eng
sher	sh er
shi	sh ir
sho	sh o
shong	sh ong
shou	sh ou
shu	sh u
shua	sh ua
shuai	sh uai
shuan	sh uan
shuang	sh uang
shui	sh ui
shun	sh un
shuo	sh uo
shv	sh v
shyi	sh i
si	s i0
so	s o
song	s ong
sou	s ou
su	s u
sua	s ua
suai	s uai
suan	s uan
suang	s uang
sui	s ui
sun	s un
suo	s uo
sv	s v
syi	s i
ta	t a
tai	t ai
tan	t an
tang	t ang
tao	t ao
te	t e
tei	t ei
ten	t en
teng	t eng
ter	t er
ti	t i
tia	t ia
tian	t ian
tiang	t iang
tiao	t iao
tie	t ie
tin	t in
ting	t ing
tiong	t iong
to	t o
tong	t ong
tou	t ou
tu	t u
tua	t ua
tuai	t uai
tuan	t uan
tuang	t uang
tui	t ui
tun	t un
tuo	t uo
tv	t v
tve	t ve
wa	w ua
wai	w uai
wan	w uan
wang	w uang
wao	w ao
we	w e
wei	w ui
wen	w un
weng	w ueng
wer	w er
wi	w i
wo	w uo
wong	w ong
wou	w ou
wu	w u
wyu	w v
xi	x i
xia	x ia
xian	x ian
xiang	x iang
xiao	x iao
xie	x ie
xin	x in
xing	x ing
xiong	x iong
xiu	x iu
xu	x v
xuan	x van
xue	x ve
xun	x vn
ya	y ia
yai	y ai
yan	y ian
yang	y iang
yao	y iao
ye	y ie
yei	y ei
yi	y i
yin	y in
ying	y ing
yo	y io
yong	y iong
you	y iu
yu	y0 v
yuan	y0 van
yue	y0 ve
yun	y0 vn
ywu	y u
za	z a
zai	z ai
zan	z an
zang	z ang
zao	z ao
ze	z e
zei	z ei
zen	z en
zeng	z eng
zer	z er
zha	zh a
zhai	zh ai
zhan	zh an
zhang	zh ang
zhao	zh ao
zhe	zh e
zhei	zh ei
zhen	zh en
zheng	zh eng
zher	zh er
zhi	zh ir
zho	zh o
zhong	zh ong
zhou	zh ou
zhu	zh u
zhua	zh ua
zhuai	zh uai
zhuan	zh uan
zhuang	zh uang
zhui	zh ui
zhun	zh un
zhuo	zh uo
zhv	zh v
zhyi	zh i
zi	z i0
zo	z o
zong	z ong
zou	z ou
zu	z u
zua	z ua
zuai	z uai
zuan	z uan
zuang	z uang
zui	z ui
zun	z un
zuo	z uo
zv	z v
zyi	z i
"""

YUE_DICT_TXT = """aa	aa
aai	aai
aau	aau
aam	aam
aan	aan
aang	aang
aap	aap
aat	aat
aak	aak
ai	ai
au	au
am	am
ang	ang
ap	ap
ak	ak
e	e
ei	ei
o	o
oi	oi
ou	ou
on	on
ong	ong
ok	ok
ung	ung
uk	uk
baa	b aa
baai	b aai
baau	b aau
baan	b aan
baang	b aang
baat	b aat
baak	b aak
bai	b ai
bau	b au
bam	b am
ban	b an
bang	b ang
bat	b at
bak	b ak
be	b e
bei	b ei
beng	b eng
bek	b ek
biu	b iu
bin	b in
bing	b ing
bit	b it
bik	b ik
bo	b o
bou	b ou
bong	b ong
bok	b ok
bui	b ui
bun	b un
bung	b ung
but	b ut
buk	b uk
paa	p aa
paai	p aai
paau	p aau
paan	p aan
paang	p aang
paak	p aak
pai	p ai
pau	p au
pan	p an
pang	p ang
pat	p at
pei	p ei
peng	p eng
pek	p ek
piu	p iu
pin	p in
ping	p ing
pit	p it
pik	p ik
po	p o
poi	p oi
pou	p ou
pong	p ong
pok	p ok
pui	p ui
pun	p un
pung	p ung
put	p ut
puk	p uk
maa	m aa
maai	m aai
maau	m aau
maan	m aan
maang	m aang
maat	m aat
maak	m aak
mai	m ai
mau	m au
man	m an
mang	m ang
mat	m at
mak	m ak
me	m e
mei	m ei
meng	m eng
mi	m i
miu	m iu
min	m in
ming	m ing
mit	m it
mik	m ik
mo	m o
mou	m ou
mong	m ong
mok	m ok
mui	m ui
mun	m un
mung	m ung
mut	m ut
muk	m uk
faa	f aa
faai	f aai
faan	f aan
faat	f aat
faak	f aak
fai	f ai
fau	f au
fan	f an
fang	f ang
fat	f at
fe	f e
fei	f ei
fiu	f iu
fo	f o
fong	f ong
fok	f ok
fu	f u
fui	f ui
fun	f un
fung	f ung
fut	f ut
fuk	f uk
daa	d aa
daai	d aai
daam	d aam
daan	d aan
daap	d aap
daat	d aat
daak	d aak
dai	d ai
dau	d au
dam	d am
dan	d an
dang	d ang
dap	d ap
dat	d at
dak	d ak
de	d e
dei	d ei
deu	d eu
deng	d eng
dek	d ek
di	d i
diu	d iu
dim	d im
din	d in
ding	d ing
dip	d ip
dit	d it
dik	d ik
do	d o
doi	d oi
dou	d ou
dong	d ong
dok	d ok
doe	d oe
doek	d oek
deoi	d eoi
deon	d eon
deot	d eot
dung	d ung
duk	d uk
dyun	d yun
dyut	d yut
taa	t aa
taai	t aai
taam	t aam
taan	t aan
taap	t aap
taat	t aat
tai	t ai
tau	t au
tam	t am
tan	t an
tang	t ang
teng	t eng
tek	t ek
tiu	t iu
tim	t im
tin	t in
ting	t ing
tip	t ip
tit	t it
tik	t ik
to	t o
toi	t oi
tou	t ou
tong	t ong
tok	t ok
toe	t oe
teoi	t eoi
teon	t eon
tung	t ung
tuk	t uk
tyun	t yun
tyut	t yut
naa	n aa
naai	n aai
naau	n aau
naam	n aam
naan	n aan
naap	n aap
naat	n aat
nai	n ai
nau	n au
nam	n am
nan	n an
nang	n ang
nap	n ap
nat	n at
nak	n ak
ne	n e
nei	n ei
ni	n i
niu	n iu
nim	n im
nin	n in
ning	n ing
nip	n ip
nik	n ik
no	n o
noi	n oi
nou	n ou
nong	n ong
nok	n ok
noeng	n oeng
neoi	n eoi
neot	n eot
nung	n ung
nuk	n uk
nyun	n yun
laa	l aa
laai	l aai
laau	l aau
laam	l aam
laan	l aan
laang	l aang
laap	l aap
laat	l aat
laak	l aak
lai	l ai
lau	l au
lam	l am
lang	l ang
lap	l ap
lat	l at
lak	l ak
le	l e
lei	l ei
lem	l em
leng	l eng
lek	l ek
li	l i
liu	l iu
lim	l im
lin	l in
ling	l ing
lip	l ip
lit	l it
lik	l ik
lo	l o
loi	l oi
lou	l ou
long	l ong
lok	l ok
loeng	l oeng
loek	l oek
leoi	l eoi
leon	l eon
leot	l eot
lung	l ung
luk	l uk
lyun	l yun
lyut	l yut
gaa	g aa
gaai	g aai
gaau	g aau
gaam	g aam
gaan	g aan
gaang	g aang
gaap	g aap
gaat	g aat
gaak	g aak
gai	g ai
gau	g au
gam	g am
gan	g an
gang	g ang
gap	g ap
gat	g at
ge	g e
gei	g ei
geng	g eng
gep	g ep
giu	g iu
gim	g im
gin	g in
ging	g ing
gip	g ip
git	g it
gik	g ik
go	g o
goi	g oi
gou	g ou
gon	g on
gong	g ong
got	g ot
gok	g ok
goe	g oe
goeng	g oeng
goek	g oek
geoi	g eoi
gu	g u
gun	g un
gung	g ung
guk	g uk
gyun	g yun
gyut	g yut
kaa	k aa
kaai	k aai
kaau	k aau
kaat	k aat
kaak	k aak
kai	k ai
kau	k au
kam	k am
kan	k an
kang	k ang
kap	k ap
kat	k at
ke	k e
kei	k ei
kek	k ek
kiu	k iu
kim	k im
kin	k in
king	k ing
kit	k it
kik	k ik
ko	k o
koi	k oi
kong	k ong
kok	k ok
koe	k oe
koeng	k oeng
koek	k oek
keoi	k eoi
ku	k u
kui	k ui
kung	k ung
kut	k ut
kuk	k uk
kyun	k yun
kyut	k yut
ngaa	ng aa
ngaai	ng aai
ngaau	ng aau
ngaam	ng aam
ngaan	ng aan
ngaang	ng aang
ngaap	ng aap
ngaat	ng aat
ngaak	ng aak
ngai	ng ai
ngau	ng au
ngam	ng am
ngan	ng an
ngang	ng ang
ngap	ng ap
ngat	ng at
ngak	ng ak
ngit	ng it
ngo	ng o
ngoi	ng oi
ngou	ng ou
ngon	ng on
ngong	ng ong
ngok	ng ok
ngung	ng ung
nguk	ng uk
haa	h aa
haai	h aai
haau	h aau
haam	h aam
haan	h aan
haang	h aang
haap	h aap
haak	h aak
hai	h ai
hau	h au
ham	h am
han	h an
hang	h ang
hap	h ap
hat	h at
hak	h ak
hei	h ei
heng	h eng
hek	h ek
hiu	h iu
him	h im
hin	h in
hing	h ing
hip	h ip
hit	h it
hik	h ik
ho	h o
hoi	h oi
hou	h ou
hon	h on
hong	h ong
hot	h ot
hok	h ok
hoe	h oe
hoeng	h oeng
heoi	h eoi
hung	h ung
huk	h uk
hyun	h yun
hyut	h yut
gwaa	gw aa
gwaai	gw aai
gwaan	gw aan
gwaang	gw aang
gwaat	gw aat
gwaak	gw aak
gwai	gw ai
gwan	gw an
gwang	gw ang
gwat	gw at
gwing	gw ing
gwik	gw ik
gwo	gw o
gwong	gw ong
gwok	gw ok
kwaa	kw aa
kwaai	kw aai
kwaang	kw aang
kwai	kw ai
kwan	kw an
kwik	kw ik
kwong	kw ong
kwok	kw ok
waa	w aa
waai	w aai
waan	w aan
waang	w aang
waat	w aat
waak	w aak
wai	w ai
wan	w an
wang	w ang
wat	w at
wing	w ing
wik	w ik
wo	w o
wong	w ong
wok	w ok
wu	w u
wui	w ui
wun	w un
wut	w ut
zaa	z aa
zaai	z aai
zaau	z aau
zaam	z aam
zaan	z aan
zaang	z aang
zaap	z aap
zaat	z aat
zaak	z aak
zai	z ai
zau	z au
zam	z am
zan	z an
zang	z ang
zap	z ap
zat	z at
zak	z ak
ze	z e
zeng	z eng
zek	z ek
zi	z i
ziu	z iu
zim	z im
zin	z in
zing	z ing
zip	z ip
zit	z it
zik	z ik
zo	z o
zoi	z oi
zou	z ou
zong	z ong
zok	z ok
zoeng	z oeng
zoek	z oek
zeoi	z eoi
zeon	z eon
zeot	z eot
zung	z ung
zuk	z uk
zyu	z yu
zyun	z yun
zyut	z yut
caa	c aa
caai	c aai
caau	c aau
caam	c aam
caan	c aan
caang	c aang
caap	c aap
caat	c aat
caak	c aak
cai	c ai
cau	c au
cam	c am
can	c an
cang	c ang
cap	c ap
cat	c at
cak	c ak
ce	c e
ceng	c eng
cek	c ek
ci	c i
ciu	c iu
cim	c im
cin	c in
cing	c ing
cip	c ip
cit	c it
cik	c ik
co	c o
coi	c oi
cou	c ou
cong	c ong
cok	c ok
coeng	c oeng
coek	c oek
ceoi	c eoi
ceon	c eon
ceot	c eot
cun	c un
cung	c ung
cuk	c uk
cyu	c yu
cyun	c yun
cyut	c yut
saa	s aa
saai	s aai
saau	s aau
saam	s aam
saan	s aan
saang	s aang
saap	s aap
saat	s aat
saak	s aak
sai	s ai
sau	s au
sam	s am
san	s an
sang	s ang
sap	s ap
sat	s at
sak	s ak
se	s e
sei	s ei
seng	s eng
sek	s ek
si	s i
siu	s iu
sim	s im
sin	s in
sing	s ing
sip	s ip
sit	s it
sik	s ik
so	s o
soi	s oi
sou	s ou
song	s ong
sok	s ok
soeng	s oeng
soek	s oek
seoi	s eoi
seon	s eon
seot	s eot
sung	s ung
suk	s uk
syu	s yu
syun	s yun
syut	s yut
jaa	j aa
jaai	j aai
jaak	j aak
jai	j ai
jau	j au
jam	j am
jan	j an
jap	j ap
jat	j at
je	j e
jeng	j eng
ji	j i
jiu	j iu
jim	j im
jin	j in
jing	j ing
jip	j ip
jit	j it
jik	j ik
jo	j o
joeng	j oeng
joek	j oek
jeoi	j eoi
jeon	j eon
jung	j ung
juk	j uk
jyu	j yu
jyun	j yun
jyut	j yut
"""
