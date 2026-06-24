import pandas


def convert_to_24h(limit, time_str, pre_func=lambda x: x):
    try:
        hh, mm, ss = map(int, time_str.split(":"))
        hh = pre_func(hh)

        if hh <= limit:
            print("convert_to_24h:", time_str)
            hh += 12
            if hh == 24:
                pass
            else:
                hh %= 24

        return f"{hh:02d}:{mm:02d}:{ss:02d}"
    except:
        print("transform error:", time_str)
        return time_str


def skip_wrong_data(x):
    return x in [583]

def skip_wrong_time(start, end):
    start = map_time_to_seconds(start)
    end = map_time_to_seconds(end)
    return end - start < 0


def skip_wrong_id(class_id, id):
    id_str = str(id)
    length = len(id_str)
    if length == 3 or length == 4:
        return class_id != id // 100
    else:
        return False


def combine_correct_id(class_id, id) -> int:
    id_str = str(id)
    length = len(id_str)
    if length == 1 or length == 2:
        return str(class_id * 100 + id).zfill(4)
    elif length == 3 or length == 4:
        if length == 3:
            return "0" + id_str
        else:
            return id_str

def map_quality_to_score(quality):
    if quality == "很好":
        return 4
    elif quality == "较好":
        return 3
    elif quality == "中等":
        return 2
    elif quality == "较差":
        return 1
    elif quality == "极差":
        return 0
    else:
        return quality

def map_scehedule_satisfaction_to_score(satisfaction):
    if satisfaction == "不满意":
        return 0
    elif satisfaction == "比较不满意":
        return 1
    elif satisfaction == "中等":
        return 2
    elif satisfaction == "较满意":
        return 3
    elif satisfaction == "满意":
        return 4
    else:
        return satisfaction

def map_time_to_seconds(time):
    hh, mm, ss = map(int, time.split(":"))
    return hh * 60 * 60 + mm * 60 + ss


def duration(start, end):
    start = map_time_to_seconds(start)
    end = map_time_to_seconds(end)
    res = 0
    if start > end:
        res = 24 * 60 * 60 - start + end
    else:
        res = end - start
    return res


original_data = pandas.read_csv("questions.csv")
del original_data["来源"]
del original_data["来源详情"]
del original_data["来自IP"]
del original_data["提交答卷时间"]
del original_data["所用时间"]
original_data = original_data.rename(
    columns={
        "序号": "number",
        "总分": "total_score",
        "1、班级": "class",
        "2、学号（仅填学号后四位 如高二一班一号就填0101，以此类推）": "id",
        "3、您每周平均睡眠质量怎么样？": "sleep_quality",
        "4、您一般中午入睡时间（如13:00，13:10，13:20，13:30等，如果中午一般不睡觉请填 0 ）": "noon_sleep_start",
        "5、您中午一般起床的时间（如14:00，14:10，14:15等，如果中午一般不睡觉请填 0 ）": "noon_sleep_end",
        "6、您晚上平均入睡时间（精确到分钟）（如23:00，23:20，23:40等）": "night_sleep_start",
        "7、您早上平均起床时间，精确到分钟（如6:25，6:35，6:45等）": "night_sleep_end",
        "8、您觉得你目前的压力指数（1到10分，1分为毫无压力，十分为压力巨大）": "pressure_score",
        "9、您认为您在第二节晚修下课之前的作业完成度情况。（完成有很大难度填1，全部能完成填10。）": "homework_finish",
        "10、如果您完不成作业，您认为会对您的睡眠质量造成影响吗？（觉得没有影响填1分，觉得影响非常大填10分）": "homework_impact",
        "11、您对新作息时间安排实施满意吗？": "schedule_satisfaction",
    }
)
original_data = original_data[
    (original_data["id"].astype(str).str.len() >= 1)
    & (original_data["id"].astype(str).str.len() <= 4)
    & (~original_data["id"].astype(str).str.endswith("0"))
]
original_data = original_data[~original_data["number"].apply(skip_wrong_data)]
original_data["class"] = original_data["class"].apply(
    lambda class_number: int(str(class_number)[2:][:-1])
)
original_data = original_data[
    ~original_data.apply(lambda x: skip_wrong_id(x["class"], x["id"]), axis=1)
]
original_data = original_data[~original_data.apply(
    lambda x: skip_wrong_time(x["noon_sleep_start"], x["noon_sleep_end"]), axis=1
)]

original_data["id"] = original_data.apply(
    lambda x: combine_correct_id(x["class"], x["id"]), axis=1
)
original_data["noon_sleep_start"] = original_data["noon_sleep_start"].apply(
    lambda x: convert_to_24h(5, x)
)
original_data["noon_sleep_end"] = original_data["noon_sleep_end"].apply(
    lambda x: convert_to_24h(5, x)
)
original_data["night_sleep_start"] = original_data["night_sleep_start"].apply(
    lambda x: convert_to_24h(12, x, lambda x: 24 if x == 0 else x)
)
original_data["sleep_quality"] = original_data["sleep_quality"].apply(
    map_quality_to_score
)
original_data["schedule_satisfaction"] = original_data["sleep_quality"].apply(
    map_scehedule_satisfaction_to_score
)
original_data["noon_duration"] = original_data.apply(
    lambda x: duration(x["noon_sleep_start"], x["noon_sleep_end"]), axis=1
)
original_data["night_duration"] = original_data.apply(
    lambda x: duration(x["night_sleep_start"], x["night_sleep_end"]), axis=1
)

science_score = pandas.read_csv("science.csv")
science_score = science_score.dropna(how="all")
science_score.to_csv("science.csv", index=False)
science_score = pandas.read_csv(
    "science.csv",
    dtype={
        "考试号": "string",
        "排名": int,
    },
)
science_score = science_score.rename(
    columns={
        "考试号": "id",
        "6科\n总分": "subjects_scores",
        "排名": "rank",
    }
)
science_score["id"] = science_score["id"].apply(lambda x: str(x)[5:][:-2])
science_score["subject_type"] = 0
science_score.to_csv("science_score.csv", index=False)

liberal_score = pandas.read_csv("liberal.csv")
liberal_score = liberal_score.dropna(how="all")
liberal_score.to_csv("liberal.csv", index=False)
liberal_score = pandas.read_csv(
    "liberal.csv",
    dtype={
        "考试号": "string",
        "排名": int,
    },
)
liberal_score = liberal_score.rename(
    columns={
        "考试号": "id",
        "6科\n总分": "subjects_scores",
        "排名": "rank",
    }
)
liberal_score["id"] = liberal_score["id"].apply(lambda x: str(x)[5:][:-2])
liberal_score["subject_type"] = 1
liberal_score.to_csv("liberal_score.csv", index=False)

all_scores = pandas.concat([science_score, liberal_score])
all_scores.to_csv("all_scores.csv", index=False)

merged_data = pandas.merge(original_data, all_scores, on="id")
merged_data.to_csv("merged_data_file.csv", index=False)

del merged_data["id"]
del merged_data["class"]
del merged_data["night_duration"]
del merged_data["noon_duration"]
del merged_data["number"]
del merged_data["total_score"]
merged_data.to_csv("out.csv", index=False)

original_data.to_csv("finish_pre.csv", index=False)
