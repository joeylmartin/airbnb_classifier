from enum import Enum


LONDON_MAX_AVAILABILITY = 90


# ── Column type taxonomy ──────────────────────────────────────────────────────

class ColType(Enum):
    ID          = "id"           # unique identifiers  — skip analysis
    URL         = "url"          # hyperlinks          — skip analysis
    TEXT        = "text"         # free-form strings   — NLP only
    CATEGORICAL = "categorical"  # discrete labels     — encode before modelling
    NUMERIC     = "numeric"      # continuous/ordinal  — use directly
    BOOLEAN     = "boolean"      # true / false
    DATE        = "date"         # datetime
    DERIVED     = "derived"      # computed from other columns


# ── Column enum ───────────────────────────────────────────────────────────────

class Col(Enum):
    """Maps every dataset column to its CSV key, display label, and ColType."""

    # ── Listing identity ──────────────────────────────────────────────────────
    ID                             = ("id",                                          "Listing ID",                          ColType.ID)
    LISTING_URL                    = ("listing_url",                                 "Listing URL",                         ColType.URL)
    SCRAPE_ID                      = ("scrape_id",                                   "Scrape ID",                           ColType.ID)
    LAST_SCRAPED                   = ("last_scraped",                                "Last scraped",                        ColType.DATE)
    SOURCE                         = ("source",                                      "Source",                              ColType.TEXT)
    NAME                           = ("name",                                        "Listing name",                        ColType.TEXT)
    DESCRIPTION                    = ("description",                                 "Description",                         ColType.TEXT)
    NEIGHBORHOOD_OVERVIEW          = ("neighborhood_overview",                       "Neighbourhood overview",              ColType.TEXT)
    PICTURE_URL                    = ("picture_url",                                 "Picture URL",                         ColType.URL)
    # ── Host identity ─────────────────────────────────────────────────────────
    HOST_ID                        = ("host_id",                                     "Host ID",                             ColType.ID)
    HOST_URL                       = ("host_url",                                    "Host URL",                            ColType.URL)
    HOST_NAME                      = ("host_name",                                   "Host name",                           ColType.TEXT)
    HOST_SINCE                     = ("host_since",                                  "Host since",                          ColType.DATE)
    HOST_LOCATION                  = ("host_location",                               "Host location",                       ColType.TEXT)
    HOST_ABOUT                     = ("host_about",                                  "Host about",                          ColType.TEXT)
    HOST_RESPONSE_TIME             = ("host_response_time",                          "Host response time",                  ColType.CATEGORICAL)
    HOST_RESPONSE_RATE             = ("host_response_rate",                          "Host response rate (%)",              ColType.NUMERIC)
    HOST_ACCEPTANCE_RATE           = ("host_acceptance_rate",                        "Host acceptance rate (%)",            ColType.NUMERIC)
    HOST_IS_SUPERHOST              = ("host_is_superhost",                           "Is superhost",                        ColType.BOOLEAN)
    HOST_THUMBNAIL_URL             = ("host_thumbnail_url",                          "Host thumbnail URL",                  ColType.URL)
    HOST_PICTURE_URL               = ("host_picture_url",                            "Host picture URL",                    ColType.URL)
    HOST_NEIGHBOURHOOD             = ("host_neighbourhood",                          "Host neighbourhood",                  ColType.TEXT)
    HOST_LISTINGS_COUNT            = ("host_listings_count",                         "Host listings count",                 ColType.NUMERIC)
    HOST_TOTAL_LISTINGS_COUNT      = ("host_total_listings_count",                   "Host total listings count",           ColType.NUMERIC)
    HOST_VERIFICATIONS             = ("host_verifications",                          "Host verifications",                  ColType.TEXT)
    HOST_HAS_PROFILE_PIC           = ("host_has_profile_pic",                        "Has profile pic",                     ColType.BOOLEAN)
    HOST_IDENTITY_VERIFIED         = ("host_identity_verified",                      "Identity verified",                   ColType.BOOLEAN)
    # ── Location ──────────────────────────────────────────────────────────────
    NEIGHBOURHOOD                  = ("neighbourhood",                               "Neighbourhood",                       ColType.TEXT)
    NEIGHBOURHOOD_CLEANSED         = ("neighbourhood_cleansed",                      "Neighbourhood (cleansed)",            ColType.CATEGORICAL)
    NEIGHBOURHOOD_GROUP_CLEANSED   = ("neighbourhood_group_cleansed",                "Neighbourhood group",                 ColType.CATEGORICAL)
    LATITUDE                       = ("latitude",                                    "Latitude",                            ColType.NUMERIC)
    LONGITUDE                      = ("longitude",                                   "Longitude",                           ColType.NUMERIC)
    # ── Property ──────────────────────────────────────────────────────────────
    PROPERTY_TYPE                  = ("property_type",                               "Property type",                       ColType.CATEGORICAL)
    ROOM_TYPE                      = ("room_type",                                   "Room type",                           ColType.CATEGORICAL)
    ACCOMMODATES                   = ("accommodates",                                "Accommodates",                        ColType.NUMERIC)
    BATHROOMS                      = ("bathrooms",                                   "Bathrooms",                           ColType.NUMERIC)
    BATHROOMS_TEXT                 = ("bathrooms_text",                              "Bathrooms (text)",                    ColType.TEXT)
    BEDROOMS                       = ("bedrooms",                                    "Bedrooms",                            ColType.NUMERIC)
    BEDS                           = ("beds",                                        "Beds",                                ColType.NUMERIC)
    AMENITIES                      = ("amenities",                                   "Amenities (raw)",                     ColType.TEXT)
    AMENITY_COUNT                  = ("amenity_count",                               "Amenity count",                       ColType.DERIVED)
    # ── Pricing ───────────────────────────────────────────────────────────────
    PRICE                          = ("price",                                       "Price (£/night)",                     ColType.NUMERIC)
    # ── Booking rules ─────────────────────────────────────────────────────────
    MINIMUM_NIGHTS                 = ("minimum_nights",                              "Minimum nights",                      ColType.NUMERIC)
    MAXIMUM_NIGHTS                 = ("maximum_nights",                              "Maximum nights",                      ColType.NUMERIC)
    MINIMUM_MINIMUM_NIGHTS         = ("minimum_minimum_nights",                      "Min. minimum nights",                 ColType.NUMERIC)
    MAXIMUM_MINIMUM_NIGHTS         = ("maximum_minimum_nights",                      "Max. minimum nights",                 ColType.NUMERIC)
    MINIMUM_MAXIMUM_NIGHTS         = ("minimum_maximum_nights",                      "Min. maximum nights",                 ColType.NUMERIC)
    MAXIMUM_MAXIMUM_NIGHTS         = ("maximum_maximum_nights",                      "Max. maximum nights",                 ColType.NUMERIC)
    MINIMUM_NIGHTS_AVG_NTM         = ("minimum_nights_avg_ntm",                      "Min. nights avg (NTM)",               ColType.NUMERIC)
    MAXIMUM_NIGHTS_AVG_NTM         = ("maximum_nights_avg_ntm",                      "Max. nights avg (NTM)",               ColType.NUMERIC)
    INSTANT_BOOKABLE               = ("instant_bookable",                            "Instant bookable",                    ColType.BOOLEAN)
    # ── Availability ──────────────────────────────────────────────────────────
    CALENDAR_UPDATED               = ("calendar_updated",                            "Calendar updated",                    ColType.DATE)
    HAS_AVAILABILITY               = ("has_availability",                            "Has availability",                    ColType.BOOLEAN)
    AVAILABILITY_30                = ("availability_30",                             "Availability (30 days)",              ColType.NUMERIC)
    AVAILABILITY_60                = ("availability_60",                             "Availability (60 days)",              ColType.NUMERIC)
    AVAILABILITY_90                = ("availability_90",                             "Availability (90 days)",              ColType.NUMERIC)
    AVAILABILITY_365               = ("availability_365",                            "Availability (365 days)",             ColType.NUMERIC)
    AVAILABILITY_EOY               = ("availability_eoy",                            "Availability (end of year)",          ColType.NUMERIC)
    CALENDAR_LAST_SCRAPED          = ("calendar_last_scraped",                       "Calendar last scraped",               ColType.DATE)
    # ── Reviews ───────────────────────────────────────────────────────────────
    NUMBER_OF_REVIEWS              = ("number_of_reviews",                           "Number of reviews",                   ColType.NUMERIC)
    NUMBER_OF_REVIEWS_LTM          = ("number_of_reviews_ltm",                       "Reviews (last 12 months)",            ColType.NUMERIC)
    NUMBER_OF_REVIEWS_L30D         = ("number_of_reviews_l30d",                      "Reviews (last 30 days)",              ColType.NUMERIC)
    NUMBER_OF_REVIEWS_LY           = ("number_of_reviews_ly",                        "Reviews (last year)",                 ColType.NUMERIC)
    REVIEWS_PER_MONTH              = ("reviews_per_month",                           "Reviews per month",                   ColType.NUMERIC)
    REVIEW_SCORES_RATING           = ("review_scores_rating",                        "Review score: rating",                ColType.NUMERIC)
    REVIEW_SCORES_ACCURACY         = ("review_scores_accuracy",                      "Review score: accuracy",              ColType.NUMERIC)
    REVIEW_SCORES_CLEANLINESS      = ("review_scores_cleanliness",                   "Review score: cleanliness",           ColType.NUMERIC)
    REVIEW_SCORES_CHECKIN          = ("review_scores_checkin",                       "Review score: check-in",              ColType.NUMERIC)
    REVIEW_SCORES_COMMUNICATION    = ("review_scores_communication",                 "Review score: communication",         ColType.NUMERIC)
    REVIEW_SCORES_LOCATION         = ("review_scores_location",                      "Review score: location",              ColType.NUMERIC)
    REVIEW_SCORES_VALUE            = ("review_scores_value",                         "Review score: value",                 ColType.NUMERIC)
    FIRST_REVIEW                   = ("first_review",                                "First review",                        ColType.DATE)
    LAST_REVIEW                    = ("last_review",                                 "Last review",                         ColType.DATE)
    # ── Occupancy / Revenue estimates ─────────────────────────────────────────
    ESTIMATED_OCCUPANCY_L365D      = ("estimated_occupancy_l365d",                   "Est. occupancy (365 days)",           ColType.NUMERIC)
    ESTIMATED_REVENUE_L365D        = ("estimated_revenue_l365d",                     "Est. revenue (365 days)",             ColType.NUMERIC)
    # ── Calculated host listings ──────────────────────────────────────────────
    CALCULATED_HOST_LISTINGS_COUNT = ("calculated_host_listings_count",              "Calc. host listings count",           ColType.NUMERIC)
    CALC_ENTIRE_HOMES              = ("calculated_host_listings_count_entire_homes",  "Calc. listings (entire homes)",       ColType.NUMERIC)
    CALC_PRIVATE_ROOMS             = ("calculated_host_listings_count_private_rooms", "Calc. listings (private rooms)",      ColType.NUMERIC)
    CALC_SHARED_ROOMS              = ("calculated_host_listings_count_shared_rooms",  "Calc. listings (shared rooms)",       ColType.NUMERIC)
    # ── Other ─────────────────────────────────────────────────────────────────
    LICENSE                        = ("license",                                     "License",                             ColType.TEXT)
    # ── Commercial intent score ───────────────────────────────────────────────
    COMMERCIAL_SCORE               = ("commercial_score",                            "Commercial score",                    ColType.DERIVED)
    IS_COMMERCIAL                  = ("is_commercial",                               "Is commercial",                       ColType.BOOLEAN)

    @property
    def key(self) -> str:
        return self.value[0]

    @property
    def label(self) -> str:
        return self.value[1]

    @property
    def col_type(self) -> ColType:
        return self.value[2]

    @classmethod
    def of_type(cls, *types: ColType) -> list["Col"]:
        """Return all Col members whose col_type is one of the given types."""
        return [c for c in cls if c.col_type in types]


# ── Commercial score ──────────────────────────────────────────────────────────

# Columns consumed by commercial_score — excluded from correlation matrices.
COMMERCIAL_SCORE_INPUTS = {
    Col.HOST_TOTAL_LISTINGS_COUNT,
    Col.AVAILABILITY_365,
    Col.ROOM_TYPE,
    Col.REVIEWS_PER_MONTH,
    Col.ESTIMATED_OCCUPANCY_L365D,
}
