from appworld import AppWorld, load_task_ids, update_root
from pathlib import Path
import os

update_root(r'.cache\appworld')
task_ids = load_task_ids("train")
task_id = task_ids[0]

with AppWorld(task_id=task_id, experiment_name='Spotify_demo') as world:
    print('Task:', world.task.instruction)

    out = world.execute("""
print(apis.api_docs.show_api_descriptions(app_name="spotify"))
print(apis.api_docs.show_api_doc(app_name="spotify", api_name="login"))
""")
    print(out)