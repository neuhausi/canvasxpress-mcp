# CanvasXpress plugin for Claude

Interactive scientific charts and dashboards from plain English, powered by
CanvasXpress — a mature open JavaScript charting library built for scientific and
bioinformatics data, with 60+ chart types: heatmaps with dendrograms, volcano and
PCA plots, Kaplan-Meier survival curves, violin/box plots, networks, genome browsers,
choropleth and cartogram maps, Sankey diagrams, and more.

## What this plugin contains

- **A remote MCP connector** pointing at the hosted CanvasXpress MCP server. The
  server turns natural-language descriptions into validated CanvasXpress JSON configs,
  renders live interactive chart views in chat (MCP Apps), builds multi-panel linked
  dashboards from a dataset or a tabular-data link, and answers parameter and
  documentation lookups. No account, sign-up, or API key is required.
- **One skill** that guides Claude through the intended tool flow: pick a chart type,
  generate, modify, validate, render, and when to use the Kaplan-Meier, map, and
  dashboard tools.

## What it runs, sends, and fetches

This plugin contains no local executables — only the remote server reference and a
Markdown skill. When Claude calls the connector's tools, the chart description and any
tabular data you provide (pasted rows, or a file link you ask it to read) are sent over
a secure connection to the CanvasXpress server to generate or validate the config. See
the privacy policy linked from the plugin listing for logging and retention details
(tool-call logs are deleted after at most 90 days). The server applies a per-address
rate limit.

## Usage

Ask Claude for a chart or dashboard in plain English:

- "Clustered heatmap of 40 genes by 12 samples with RdBu colors and dendrograms on both axes"
- "Kaplan-Meier survival curve comparing two treatment arms with a risk table"
- "Suggest a dashboard from this penguins dataset" (then paste the rows or give a data link)
- "Choropleth map of the US colored by rate per state"

## Links

The homepage, repository, privacy policy, and support links for this plugin are listed
in the plugin metadata shown on its directory page. License: MIT.
