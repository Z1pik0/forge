from appworld import AppWorld, load_task_ids, update_root

update_root(r'.cache/appworld')
task_ids = load_task_ids('train')
task_id = task_ids[0]


with AppWorld(task_id=task_id, experiment_name='Demo_test_spotify', remote_environment_url="http://127.0.0.1:8000", remote_docker=True) as world:
    print('Task:', world.task.instruction)


    out1 = world.execute("""
# print(apis.api_docs.show_api_descriptions(app_name='supervisor'))
# print(apis.supervisor.show_profile())
passwords = {x['account_name']: x['password'] for x in apis.supervisor.show_account_passwords()}
spotify_password = passwords['spotify']

profile = apis.supervisor.show_profile()

# print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))
res = apis.spotify.login(username=profile['email'], password=spotify_password)

playlists = apis.spotify.show_playlist_library(access_token=res['access_token'], is_public=False, page_index=0)


# print(apis.api_docs.show_api_doc(app_name='spotify', api_name='show_playlist_library'))

# print(playlists[0]['title'])

tracks = set()

for playlist in playlists: 
    for song in playlist['song_ids']:
        tracks.add(int(song))

# print(tracks, len(tracks))

# print(apis.api_docs.show_api_doc(app_name='spotify', api_name='show_song'))

bst_song = apis.spotify.show_song(song_id=list(tracks)[0])

for track in tracks:
    song = apis.spotify.show_song(song_id=track)
    if bst_song['like_count'] < song['like_count']:
        bst_song = song


# print(apis.api_docs.show_api_descriptions(app_name='supervisor'))
# print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='complete_task'))

print(apis.supervisor.complete_task(answer=bst_song['title']))


""")
    print(out1)

    print("Задача завершена?", world.task_completed())
    # print(world.evaluate().report())
    tracker = world.evaluate()
    print(tracker.to_dict())

#     out2 = world.execute("""
# # print(apis.api_docs.show_api_descriptions(app_name='spotify', api_name='login'))
# print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))
#     """)


#     print(world.execute("""
# print(apis.api_docs.show_api_doc(app_name='spotify', api_name='show_playlist'))
#     """))