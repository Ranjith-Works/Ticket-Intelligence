# Chunk: Dashboard & Sync (CloudSync / TeamBoard)

## Features
- Real-time dashboard widgets, drag-and-drop layout, and cross-device sync (CloudSync).
- TeamBoard collaborative boards with live presence.

## FAQs
- **Q: The dashboard is slow or times out.** Check the status page, clear cache, and confirm network. Widget count >30 degrades load; reduce widgets.
- **Q: Sync is stuck / data not updating.** Force a manual sync (Settings → Sync → Sync now); confirm the device is online.
- **Q: Dashboard keeps disconnecting.** Often an idle-timeout or unstable network; see SYNC-503.

## Known Issues
- KI-D1: Summary widget total can miscount immediately after adding a record; refresh corrects it.
- KI-D2: Duplicate rows may appear briefly during sync conflicts; they de-duplicate on next sync.

## Error Codes
- **SYNC-503**: Sync service unavailable; retry, check status page.
- **DASH-500**: Dashboard render error; clear cache and reload.
- **DASH-504**: Widget data fetch timed out; reduce widgets or narrow range.

## API
- `GET /v1/dashboard/widgets` -> widget config.
- `POST /v1/sync/trigger` -> {sync_id, status}.

## User Manual (excerpt)
To force a sync: Settings → Sync → "Sync now". If the dashboard times out (DASH-504),
reduce the number of active widgets and reload.
