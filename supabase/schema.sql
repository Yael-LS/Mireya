-- Ejecutar una vez en el SQL Editor de Supabase.
create extension if not exists "pgcrypto";

create table if not exists public.chat_sessions (
  id uuid primary key default gen_random_uuid(),
  title text not null default 'Nueva conversación',
  user_id text not null default 'default',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.messages (
  id uuid primary key default gen_random_uuid(),
  session_id uuid not null references public.chat_sessions(id) on delete cascade,
  role text not null check (role in ('user', 'assistant')),
  content text not null check (char_length(content) > 0),
  created_at timestamptz not null default now()
);

create index if not exists chat_sessions_user_updated_at_idx
  on public.chat_sessions (user_id, updated_at desc);
create index if not exists messages_session_created_at_idx
  on public.messages (session_id, created_at asc);

create or replace function public.touch_chat_session()
returns trigger language plpgsql as $$
begin
  update public.chat_sessions set updated_at = now() where id = new.session_id;
  return new;
end;
$$;

drop trigger if exists messages_touch_session on public.messages;
create trigger messages_touch_session
after insert on public.messages
for each row execute function public.touch_chat_session();

-- Modo de la conversación: "nostalgia" cuando nace de un momento del Refugio.
-- ("chat_mode" y no "mode": PostgREST confunde "mode" con la función de agregado).
alter table public.chat_sessions add column if not exists chat_mode text not null default 'normal';

-- El Refugio: todo lo que le hace bien a Mireya (canciones, series, momentos…).
create table if not exists public.refugio_items (
  id uuid primary key default gen_random_uuid(),
  kind text not null check (kind in ('song', 'series', 'kdrama', 'anime', 'movie', 'book', 'quote', 'moment', 'other')),
  title text not null check (char_length(title) > 0),
  creator text,
  note text,
  url text,
  photo_path text,
  moment_date date,
  source text not null default 'manual' check (source in ('profile', 'memory', 'manual')),
  source_ref text,
  confidence real,
  hidden boolean not null default false,
  created_at timestamptz not null default now()
);

create index if not exists refugio_items_kind_idx on public.refugio_items (kind, created_at desc);

-- Clave del Refugio (una sola fila; solo el hash PBKDF2, nunca la clave).
create table if not exists public.refugio_lock (
  id int primary key default 1 check (id = 1),
  pin_hash text not null,
  hint text,
  updated_at timestamptz not null default now()
);

-- Reacción con corazón a un mensaje.
alter table public.messages add column if not exists hearted boolean not null default false;

-- Fotos en el chat: la foto vive en el bucket privado «refugio» (carpeta chat/).
-- Un mensaje puede ser solo la foto, sin texto.
alter table public.messages add column if not exists photo_path text;
-- Si la guardó como momento del Refugio.
alter table public.messages add column if not exists refugio_item_id uuid references public.refugio_items(id) on delete set null;
-- Varias fotos (hasta 4): sus rutas en orden, y cuáles guardó como momento del
-- Refugio ({ruta: id del momento}). photo_path y refugio_item_id quedan para los
-- mensajes de antes (se copian aquí abajo).
alter table public.messages add column if not exists photo_paths text[] not null default '{}';
alter table public.messages add column if not exists photo_moments jsonb not null default '{}'::jsonb;
update public.messages set photo_paths = array[photo_path]
  where photo_path is not null and cardinality(photo_paths) = 0;
update public.messages set photo_moments = jsonb_build_object(photo_path, refugio_item_id)
  where photo_path is not null and refugio_item_id is not null and photo_moments = '{}'::jsonb;
alter table public.messages drop constraint if exists messages_content_check;
alter table public.messages add constraint messages_content_check
  check (char_length(content) > 0 or photo_path is not null or cardinality(photo_paths) > 0);

-- Caja de ideas: lo que a Mireya le gustaría que su scrapbook tuviera después.
create table if not exists public.scrapbook_ideas (
  id uuid primary key default gen_random_uuid(),
  text text not null check (char_length(text) between 1 and 300),
  done boolean not null default false,
  done_at timestamptz,
  created_at timestamptz not null default now()
);

-- El diario de Mireya: vive aparte del biógrafo, nada de esto llega a la IA.
create table if not exists public.diary_folders (
  id uuid primary key default gen_random_uuid(),
  name text not null check (char_length(name) between 1 and 40),
  color text not null,
  used_at timestamptz not null default now(),
  created_at timestamptz not null default now()
);

create table if not exists public.diary_entries (
  day date primary key,
  body text not null default '',
  feel text not null default '',
  moods text[] not null default '{}',
  items jsonb not null default '[]',
  folder_id uuid references public.diary_folders(id) on delete set null,
  ink text not null default '#27405f',
  font text not null default 'caveat',
  updated_at timestamptz not null default now()
);

create table if not exists public.diary_letters (
  id uuid primary key default gen_random_uuid(),
  open_on date not null,
  sealed boolean not null,
  opened boolean not null default false,
  body text not null,
  ink text,
  font text,
  created_at timestamptz not null default now()
);

-- Una sola fila con el calendario y las preferencias.
create table if not exists public.diary_settings (
  id int primary key default 1 check (id = 1),
  era_by int[] not null default '{0,1,2,3,4,5,6,7,8,9,10,11}',
  cal_see int not null default 30,
  bg_all text,
  bg_month jsonb not null default '{}',
  my_bg text,
  ink text not null default '#27405f',
  font text not null default 'caveat'
);

-- Carpetitas de ejemplo: clasifican días, para que se entienda para qué sirven.
insert into public.diary_folders (name, color)
select name, color from (values
  ('Días felices', '#cfe4f6'), ('Días grises', '#b5d4ef'), ('Para no olvidar', '#ffffff'), ('Para volver a leer', '#d6dcf6')
) as ejemplos(name, color)
where not exists (select 1 from public.diary_folders);

-- Clave del diario (una sola fila; solo el hash, nunca la clave).
create table if not exists public.diary_lock (
  id int primary key default 1 check (id = 1),
  pin_hash text not null,
  hint text,
  updated_at timestamptz not null default now()
);

-- ---------- Lo que me acompaña: canciones y series de cada etapa ----------
create table if not exists public.companion_songs (
  id uuid primary key default gen_random_uuid(),
  spotify_id text,
  title text not null,
  artist text not null,
  album text,
  cover_url text,
  spotify_url text,
  lyric text,
  note text,
  mood text check (mood in ('heartbreak', 'strength', 'nostalgia', 'dance')),
  mood_label text,
  share boolean not null default true,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists companion_songs_created_idx on public.companion_songs (created_at desc);

-- Canción del día, de la semana (period = lunes) y del mes (period = día 1).
create table if not exists public.companion_picks (
  kind text not null check (kind in ('day', 'week', 'month')),
  period date not null,
  song_id uuid not null references public.companion_songs(id) on delete cascade,
  primary key (kind, period)
);

create table if not exists public.companion_series (
  id uuid primary key default gen_random_uuid(),
  tmdb_id int unique,
  title text not null,
  alt_title text,
  original_title text,
  poster_url text,
  backdrop_url text,
  kind text not null default 'series',
  year text,
  seasons jsonb not null default '[]',
  total_episodes int not null default 0,
  status text not null default 'watching' check (status in ('pending', 'watching', 'finished', 'paused', 'dropped')),
  note text,
  characters text[] not null default '{}',
  final_opinion text,
  rating int check (rating between 1 and 5),
  share boolean not null default true,
  started_at date,
  finished_at date,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.companion_episodes (
  id uuid primary key default gen_random_uuid(),
  series_id uuid not null references public.companion_series(id) on delete cascade,
  season int not null,
  episode int not null,
  title text,
  note text,
  watched_at timestamptz not null default now(),
  unique (series_id, season, episode)
);
create index if not exists companion_episodes_watched_idx on public.companion_episodes (watched_at desc);

-- Lo que el biógrafo escribió de cada mes (se genera solo cuando ella lo pide).
create table if not exists public.companion_months (
  month date primary key,
  summary text not null,
  updated_at timestamptz not null default now()
);

-- ---------- Nadie me preguntó: el muro de lo que anda haciendo ----------
create table if not exists public.wall_posts (
  id uuid primary key default gen_random_uuid(),
  text text not null default '' check (char_length(text) <= 2000),
  photos text[] not null default '{}',
  created_at timestamptz not null default now(),
  check (text <> '' or cardinality(photos) > 0)
);
create index if not exists wall_posts_created_idx on public.wall_posts (created_at desc);
-- Sin políticas: solo el backend (service role) puede leerlo o escribirlo.
alter table public.wall_posts enable row level security;
-- Canción, serie o enlace que acompaña; estrella de favoritas; dibujito elegido (null: lo pone la página).
alter table public.wall_posts add column if not exists extra jsonb;
alter table public.wall_posts add column if not exists favorite boolean not null default false;
alter table public.wall_posts add column if not exists doodle text;
alter table public.wall_posts drop constraint if exists wall_posts_check;
alter table public.wall_posts drop constraint if exists wall_posts_not_empty;
alter table public.wall_posts add constraint wall_posts_not_empty check (text <> '' or cardinality(photos) > 0 or extra is not null);

-- El backend usa SUPABASE_SERVICE_ROLE_KEY. Si se habilita acceso directo desde
-- el navegador, activa RLS y crea políticas ligadas a auth.uid() antes de ello.

-- Audios en el chat (uno por mensaje, hasta 5 minutos): viven en el bucket
-- privado «refugio» (carpeta chat/audio/). El modelo los escucha una vez; en el
-- historial ve solo audio_transcript (lo que se dijo).
alter table public.messages add column if not exists audio_path text;
alter table public.messages add column if not exists audio_seconds int;
alter table public.messages add column if not exists audio_transcript text;
alter table public.messages drop constraint if exists messages_content_check;
alter table public.messages add constraint messages_content_check
  check (char_length(content) > 0 or photo_path is not null or cardinality(photo_paths) > 0 or audio_path is not null);

-- Videos en el chat (uno por mensaje, hasta 30 segundos): viven en el bucket
-- privado «refugio» (carpeta chat/video/). El modelo los ve una vez; después
-- solo usa video_notes (lo que se ve y lo que se dice).
alter table public.messages add column if not exists video_path text;
alter table public.messages add column if not exists video_seconds int;
alter table public.messages add column if not exists video_poster text;
alter table public.messages add column if not exists video_notes text;
alter table public.messages drop constraint if exists messages_content_check;
alter table public.messages add constraint messages_content_check
  check (char_length(content) > 0 or photo_path is not null or cardinality(photo_paths) > 0 or audio_path is not null or video_path is not null);
