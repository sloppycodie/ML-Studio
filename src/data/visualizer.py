import plotly.express as px

def create_histogram(df,column):
    fig = px.histogram(df,x=column,title=f"Distribution of {column}",labels={column:column},template='plotly_white')
    fig.update_layout(xaxis_title=column,yaxis_title="Frequency",bargap=0.05)
    return fig

def create_boxplot(df, column):
    fig = px.box(
        df,
        y=column,
        title=f"Boxplot of {column}",
        template="plotly_white"
    )

    fig.update_layout(
        yaxis_title=column
    )

    return fig

def create_correlation_heatmap(df):
    numerical_df = df.select_dtypes(include="number")

    correlation = numerical_df.corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap"
    )

    return fig

def create_scatterplot(df, x_column, y_column):
    fig = px.scatter(
        df,
        x=x_column,
        y=y_column,
        title=f"{x_column} vs {y_column}",
        labels={
            x_column: x_column,
            y_column: y_column
        },
        template="plotly_white"
    )

    fig.update_layout(
        xaxis_title=x_column,
        yaxis_title=y_column
    )

    return fig