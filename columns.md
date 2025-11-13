| Column Name | DType | Keep | Non-Null Count | Missing Values | Comment |
|---|---|---|---|---|---|
| serviceCharge | float64 | ✅ | 326 | to Median | linear relationship with cost |
| heatingType | object; Categorical | ✅ | 271 | to Category 'Unknown' | |
| newlyConst | bool | ✅ | 346 | to False | whether newly constructed |
| balcony | bool | ✅ | 346 | to False | |
| picturecount | int64 | ✅ | 346 | to Median | |
| pricetrend | float64 | ✅ | 345 | to Median | no idea what this is, but slightly non-linear relationship with totalCost |
| telekom UploadSpeed | float64; ordered Categorical | ✅ | 294 | new Category 'Unknown' | discretize to unordered Categorical 40, <40, Unknown |
| totalRent | float64 | ✅ | 213 | calculate from baseRent + serviceCharge if possible else drop | required |
| noParkSpaces | float64; Categorical | ✅ | 179 | to False | convert to bool (NaN and Category '0' to False else True)|
| hasKitchen | bool | ✅ | 346 | Drop (might have nuanced relation to cost) | |
| cellar | bool | ✅ | 346 | to False | |
| yearConstructed Range | float64 | ✅ | 277 | to Median | we actually choose this over yearConstructed, see remark on Range Suffix |
| houseNumber | object; Categorical (convert all to 'Known') | ✅ | 200 | new Category 'Unknown' | |
| livingSpace | float64 | ✅ | 346 | drop | |
| condition | object; Categorical | ✅ | 262 | new Category 'Unknown' | |
| interiorQual | object; Categorical | ✅ | 230 | new Category 'Unkown' | |
| petsAllowed | object; Ordered Categorical (no, negotiable, yes) | ✅ | 193 | to Negotiable | |
| streetPlain | object; Categorical (convert all to 'Known') | ✅ | 200 | new Category 'Unknown' | |
| lift | bool | ✅ | 346 | to False | |
| typeOfFlat | object; Categorical | ✅ | 311 | new Category 'Unknown' | might wanna merge some marginal categories |
| noRooms | float64 | ✅ | 346 | drop | |
| thermalChar | float64 | ✅ | 185 | to bad value | ~Wärmedämmung; slightly negative linear correlation with cost; ideally: split to bool ('known' vs 'unkown') + numeric with bad values for 'unknown' |
| floor | float64; Categorical | ✅ | 263 | to Category 'Unknown' | merge >2 to a single Category |
| numberOfFloors | float64; Categorical | ✅ | 231 | to Category 'Unknown' | merge >2 to a single Category |
| garden | bool | ✅ | 346 | to False | |
| regio3 | object; Categorical | ✅ | 346 | to 'Unknown' | District (e.g. "Kreuzviertel") |
| description | object; Categorical (convert all to 'Known') | ✅ | 340 | to 'Unknown' | |
| facilities | object; Categorical (convert all to 'Known') | ✅ | 277 | to 'Unknown' | |
| heatingCosts | float64 | ✅ | 78 | to Category 'Unknown' | due to many NaNs: switch to bool Categorical |
| energyEfficiency Class | object; Categorical (partly ordered) | ✅ | 127 | to existing Category 'NO_INFORMATION' | split into 2: ordered Categorical with 'NO_INFORMATION' as 'G' + Categorical 'Known' vs 'NO_INFORMATION' |
| lastRefurbish | float64 | ✅ | 105 | | do some calculation with yearConstructed |
| electricityBasePrice | float64; Categorical bool | ✅ | 50 | to Category 'Unknown' | to Categorical bool |
| date | object; Categorical | ✅ | 346 | to Category 'Unknown' | even though being ordered, for passive NaN programming I stick with unordered |
| regio1 | object | 🚫 | 346 |  | no information (all "Nordrhein_Westfalen") |
| telekomTvOffer | object | 🚫 | 294 | | no information |
| telekomHybrid UploadSpeed | float64 | 🚫 | 27 | | no information |
| yearConstructed | float64 | 🚫 | 277 | | redundant information as we keep yearConstructedRange |
| scoutId | int64 | 🚫 | 346 | | no information |
| firingTypes | object | 🚫 | 272 | | ~redundant due to heatingType |
| geo_bln | object | 🚫 | 346 |  | no information (all "Nordrhein_Westfalen") |
| baseRent | float64 | 🚫 | 346 | | restriction |
| geo_krs | object | 🚫 | 346 |  | no information (all "Münster") 
| street | object | 🚫 | 346 | | redundant due to streetPlain (street calculated on streetPlain by replacing missing Categories with 'no_information')|
| baseRentRange | int64 | 🚫 | 346 | | redundant information, see remark on Range Suffix|
| geo_plz | int64 | 🚫 | 346 | | redundant to to regio3 |
| noRoomsRange | int64 | 🚫 | 346 | | redundant information, see remark on Range Suffix|
| livingSpaceRange | int64 | 🚫 | 346 | | redundant information, see remark on Range Suffix|
| regio2 | object | 🚫 | 346 |  | no information (all "Münster") |
| electricityKwhPrice | float64 | 🚫 | 50 | | redundant due to electricityBasePrice |
| americanArea | float64 | 🚫 | 346 | | redundant to livingSpace |

# Insights
- "Range" Suffix
  - used in 4 columns
  - discretizes the corresponding continuous variable
  - discretization according to a probably hand-crafted (and therefore potentially useful) axis transformation (e.g. exponential)
  - still, in most cases we should be better of with the original continuous variable