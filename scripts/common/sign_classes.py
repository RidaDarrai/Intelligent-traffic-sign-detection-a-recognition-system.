"""Shared GTSRB/GTSDB sign class definitions.

The 43-class taxonomy is identical for both benchmarks (GTSDB annotations
reference GTSRB class IDs). Names follow the official GTSRB `signnames.csv`;
the `tag` field follows the grouping published in the GTSDB `ReadMe.txt`
(prohibitory / mandatory / danger / other).
"""

SIGN_NAMES = [
    "Speed limit 20km/h",
    "Speed limit 30km/h",
    "Speed limit 50km/h",
    "Speed limit 60km/h",
    "Speed limit 70km/h",
    "Speed limit 80km/h",
    "End of speed limit 80km/h",
    "Speed limit 100km/h",
    "Speed limit 120km/h",
    "No passing",
    "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 metric tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve to the left",
    "Dangerous curve to the right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 metric tons",
]

# Grouping as published in GTSDB ReadMe.txt (the official benchmark's three
# evaluation groups plus the explicitly-labelled "other" signs).
SIGN_TAGS = [
    "prohibitory", "prohibitory", "prohibitory", "prohibitory", "prohibitory",
    "prohibitory", "other", "prohibitory", "prohibitory", "prohibitory",
    "prohibitory", "danger", "other", "other", "other",
    "prohibitory", "prohibitory", "other",
    "danger", "danger", "danger", "danger", "danger", "danger", "danger",
    "danger", "danger", "danger", "danger", "danger", "danger", "danger",
    "other",
    "mandatory", "mandatory", "mandatory", "mandatory", "mandatory",
    "mandatory", "mandatory", "mandatory",
    "other", "other",
]

assert len(SIGN_NAMES) == len(SIGN_TAGS) == 43

# The three GTSDB evaluation groups (class IDs), as listed on the official
# benchmark page. Signs outside these groups are the "other" tag above.
GTSDB_SUPERCLASS_IDS = {
    "prohibitory": [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16],
    "mandatory": [33, 34, 35, 36, 37, 38, 39, 40],
    "danger": [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
}


def class_name(class_id: int) -> str:
    return SIGN_NAMES[class_id]


def class_tag(class_id: int) -> str:
    return SIGN_TAGS[class_id]
