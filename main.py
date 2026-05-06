import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

df = px.data.gapminder()
df = df.drop_duplicates().reset_index(drop=True)

num = df.select_dtypes(include="number").columns.tolist()
cat = df.columns.difference(num).tolist()

for c in num:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    df[c] = df[c].fillna(df[c].median())

for c in cat:
    df[c] = df[c].astype("string")
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].mode().iloc[0])

for c in ["country", "continent"]:
    df[c] = df[c].astype("category")

print("строк:", len(df))

plt.figure(figsize=(8, 4))
sns.histplot(df, x="lifeExp", bins=30, kde=True)
plt.title("Seaborn: lifeExp (hist + kde)")
plt.xlabel("lifeExp")
plt.ylabel("count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.scatterplot(df, x="gdpPercap", y="lifeExp", hue="continent", alpha=0.7)
plt.title("Seaborn: gdpPercap vs lifeExp")
plt.xlabel("gdpPercap")
plt.ylabel("lifeExp")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(df, x="continent", y="lifeExp")
plt.title("Seaborn: lifeExp по continent")
plt.xlabel("continent")
plt.ylabel("lifeExp")
plt.tight_layout()
plt.show()

cor = df[num].corr()
plt.figure(figsize=(7, 5))
sns.heatmap(cor, cmap="coolwarm", center=0)
plt.title("Seaborn: heatmap корреляций")
plt.xlabel("признаки")
plt.ylabel("признаки")
plt.tight_layout()
plt.show()

p = df[df["year"] == df["year"].max()].copy()

f1 = px.scatter(
    p, x="gdpPercap", y="lifeExp", color="continent",
    title="Plotly: scatter gdpPercap vs lifeExp",
    labels={"gdpPercap": "gdpPercap", "lifeExp": "lifeExp"}
)
f1.show()

t = df.groupby("year", as_index=False)["lifeExp"].mean()
f2 = px.line(
    t, x="year", y="lifeExp",
    title="Plotly: line avg lifeExp по годам",
    labels={"year": "year", "lifeExp": "avg lifeExp"}
)
f2.show()

b = df.groupby("continent", as_index=False)["pop"].mean()
f3 = px.bar(
    b, x="continent", y="pop",
    title="Plotly: bar avg pop по continent",
    labels={"continent": "continent", "pop": "avg pop"}
)
f3.show()

f4 = px.imshow(
    cor, text_auto=False, color_continuous_scale="RdBu", zmin=-1, zmax=1,
    title="Plotly: heatmap корреляций"
)
f4.update_xaxes(title="признаки")
f4.update_yaxes(title="признаки")
f4.show()

f5 = px.scatter(
    df, x="gdpPercap", y="lifeExp", color="continent",
    animation_frame="year", animation_group="country",
    hover_name="country", log_x=True, size="pop", size_max=35,
    title="Plotly: интерактивный scatter (slider по year)",
    labels={"gdpPercap": "gdpPercap", "lifeExp": "lifeExp", "year": "year"}
)
f5.show()


