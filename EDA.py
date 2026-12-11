
#  EXPLORATORY DATA ANALYSIS (EDA)
display(pd.DataFrame({
    'rows': [len(train), len(dev)],
    'prompts': [train.prompt_id.nunique(), dev.prompt_id.nunique()],
    'labels': ['yes', 'yes']
}, index=['train', 'dev']))
display(train[train.prompt_id == train.prompt_id.iloc[0]][['id', 'form', 'text', 'label']])
fig, ax = plt.subplots(figsize=(7, 2.6))
counts = train.drop_duplicates('prompt_id').label.value_counts().sort_index()
ax.barh(NAMES, counts.values, color=COLORS)
for i, v in enumerate(counts.values):
    ax.text(v, i, f' {v:,}', va='center')
ax.set_title('Train prompts per label')
ax.invert_yaxis()
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.show()
