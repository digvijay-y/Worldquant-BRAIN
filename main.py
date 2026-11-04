import ace_lib as ace, helpful_functions as hf, pandas as pd, requests, plotly.express as px, tqdm

s = ace.start_session()

ace.check_session_timeout(s)

s = ace.check_session_and_relogin(s)

ace.get_datasets(s,
                 instrument_type='Equity',
                 region= 'GLB',
                 delay='1',
                 universe='MINVOL1M',
                 theme='true')

datasets_df = ace.get_datasets(s)

datasets_df.head()