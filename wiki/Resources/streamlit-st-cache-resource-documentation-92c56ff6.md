---
id: 20261204T145655Z_92c56ff6
title: Streamlit st.cache_resource documentation
category: Resources
tags:
- streamlit
- caching
- st-cache-resource
- python
- documentation
summary: st.cache_resource decorates functions that return shared resources like DB
  connections or ML models, providing global or session‑scoped caching with options
  for TTL, max entries, validation, and custom hashing.
source_type: link
source_origin: https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource
created_at: '2026-12-04T14:56:55.627971+00:00'
updated_at: '2026-12-05T11:53:11.432705+00:00'
links: []
---

# Streamlit st.cache_resource documentation

> **Summary:** st.cache_resource decorates functions that return shared resources like DB connections or ML models, providing global or session‑scoped caching with options for TTL, max entries, validation, and custom hashing.  
> **Source:** https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource

## Content
st.cache_resource - Streamlit Docs

st.cache_resource is used to cache functions that return shared, global resources (e.g. database connections, ML models).

st.cache_resource - Streamlit Docs
Show API reference for
Version
v
1.67.0
expand_more
star
Tip
This page only contains information on the
st.cache_resource
API. For a deeper dive into caching and how to use it, check out
Caching
.
st.cache_resource
Decorator to cache functions that return resource objects (e.g. database connections, ML models).
Cached objects can be global or session-scoped. Global resources are
shared across all users, sessions, and reruns. Session-scoped resources are
scoped to the current session and are removed when the session disconnects.
Global resources must be thread-safe. If thread safety is an issue,
consider using a session-scoped cache or storing the resource in
st.session_state
instead.
You can clear a function's cache with
func.clear()
or clear the entire
cache with
st.cache_resource.clear()
.
A function's arguments must be hashable to cache it. Streamlit makes a
best effort to hash a variety of objects, but the fallback hashing method
requires that the argument be pickleable, also. If you have an unhashable
argument (like a database connection) or an argument you want to exclude
from caching, use an underscore prefix in the argument name. In this case,
Streamlit will return a cached value when all other arguments match a
previous function call. Alternatively, you can declare custom hashing
functions with
hash_funcs
.
Objects cached by
st.cache_resource
act like singletons and can
mutate. To cache data and return copies, use
st.cache_data
instead.
To learn more about caching, see
Caching overview
.
Cached functions can be synchronous or asynchronous. To cache an asynchronous
function, define it with
async def
. Calling a cached asynchronous function
returns an awaitable, which you must await (for example, with
asyncio.run
).
On a cache miss, Streamlit runs the function and caches its awaited return
value. On a cache hit, Streamlit returns the cached value without rerunning
the function. The caller is responsible for driving the awaitable.
Note
Calls to a decorated coroutine function remain awaitable, but
inspect.iscoroutinefunction
does not identify the decorated callable
as a coroutine function. Callback frameworks that rely on this check
should receive a separate
async def
adapter that awaits the cached
function.
inspect.unwrap
bypasses caching. For details, see GitHub
issue
#16803
.
Warning
Caching a live, event-loop-bound async object (such as an async
client) is not supported. Streamlit may close event loops in its
normal operation and make such a cached object raise an
Event loop closed
error. Cache resources that remain valid
independently of the event loop that created them.
To upvote support for caching event-loop-bound async resources, see
GitHub issue
#16801
.
Function signature
[source]
st.cache_resource(func, *, ttl, max_entries, show_spinner, show_time=False, validate, hash_funcs=None, on_release=None, scope="global", refresh_mode="foreground")
Parameters
func
(callable)
The function that creates the cached resource. Streamlit hashes the
function's source code.
ttl
(float, timedelta, str, or None)
The maximum age of a returned entry from the cache. This can be one
of the following values:
None
if cache entries should never expire (default).
A number specifying the time in seconds.
A string specifying the time in a format supported by
Pandas's
Timedelta constructor
,
e.g.
"1D"
,
"1.5 days"
, or
"1h23s"
. Note that number strings
without units are treated by Pandas as nanoseconds.
A
timedelta
object from
Python's built-in datetime library
,
e.g.
timedelta(days=1)
.
Changes to this value will trigger a new cache to be created.
max_entries
(int or None)
The maximum number of entries to keep in the cache, or None
for an unbounded cache. When a new entry is added to a full cache,
the oldest cached entry will be removed. Defaults to None.
Changes to this value will trigger a new cache to be created.
show_spinner
(bool or str)
Enable the spinner. Default is True to show a spinner when there is
a "cache miss" and the cached resource is being created. If string,
value of show_spinner param will be used for spinner text.
show_time
(bool)
Whether to show the elapsed time next to the spinner text. If this is
False
(default), no time is displayed. If this is
True
,
elapsed time is displayed with a precision of 0.1 seconds. The time
format is not configurable.
validate
(callable or None)
An optional validation function for cached resources.
validate
is called
each time the cached value is accessed. It receives the cached value as
its only parameter and it must return a boolean. If
validate
returns
False, the current cached value is discarded, and the decorated function
is called to compute a new value. This is useful e.g. to check the
health of database connections.
validate
must be a synchronous
function; coroutine functions (
async def
) aren't supported.
hash_funcs
(dict or None)
Mapping of types or fully qualified names to hash functions.
This is used to override the behavior of the hasher inside Streamlit's
caching mechanism: when the hasher encounters an object, it will first
check to see if its type matches a key in this dict and, if so, will use
the provided function to generate a hash for it. See below for an example
of how this can be used.
on_release
(callable or None)
A function to call when an entry is removed from the cache.
The removed item will be provided to the function as an argument.
on_release
must be a synchronous function; coroutine functions
(
async def
) aren't supported.
This is only useful for caches that remove entries normally.
Most commonly, this is used session-scoped caches to release
per-session resources. This can also be used with
max_entries
or
ttl
settings.
TTL expiration only happens when expired resources are accessed.
Therefore, don't rely on TTL expiration to guarantee timely cleanup.
Also, expiration can happen on any script run. Ensure that
on_release
functions are thread-safe and don't rely on session
state.
The
on_release
function isn't guaranteed to be called when an
app is shut down.
scope
("global" or "session")
The scope for the resource cache. If this is
"global"
(default),
the resource is cached globally. If this is
"session"
, the
resource is removed from the cache when the session disconnects.
Because a session-scoped cache is cleared when a session disconnects,
an unstable network connection can cause the cache to populate
multiple times in a single session. If this is a problem, you might
consider adjusting the
server.websocketPingInterval
configuration option.
refresh_mode
("foreground" or "background")
How to refresh a cached resource once its
ttl
expires. This can be
one of the following:
"foreground"
(default): When the
ttl
expires, the next access
runs the cached function synchronously. The app rerun waits until the new
resource is ready.
"background"
: Return the expired resource immediately and update it
in the background. By default, Streamlit can keep returning the expired
resource for one extra
ttl
; after that, the next call waits for a
new resource. To change how long expired resources can be returned, use
the
runner.cacheBackgroundRefreshTTLMultiplier
configuration option.
This mode requires a
ttl
. If you set
on_release
,
Streamlit calls it for the old resource after a successful update.
It is not supported for coroutine functions. To upvote support for
this combination, see GitHub issue
#16800
.
Note
A function that refreshes in the background can't use session-specific
features such as
st.session_state
. Pass any required session values
as arguments instead. The function also shouldn't contain Streamlit
commands that display elements. Streamlit doesn't replay these elements
for cached results and shows a warning when the function creates them.
Examples
Example 1: Global cache
By default, an
@st.cache_resource
-decorated function uses a global cache.
import streamlit as st
@st.cache_resource
def get_database_session(url):
# Create a database session object that points to the URL.
return session
s1 = get_database_session(SESSION_URL_1)
# Actually executes the function, since this is the first time it was
# encountered.
s2 = get_database_session(SESSION_URL_1)
# Does not execute the function. Instead, returns its previously computed
# value. This means that now the connection object in s1 is the same as in s2.
s3 = get_database_session(SESSION_URL_2)
# This is a different URL, so the function executes.
Example 2: Session-scoped cache
By passing
scope="session"
, an
@st.cache_resource
-decorated function
uses a session-scoped cache. You can also use
on_release
to clean up
resources when they are no longer needed.
import streamlit as st
@st.cache_resource(scope="session", on_release=lambda sess: sess.close())
def get_database_session(url):
# Create a database session object that points to the URL.
return session
Example 3: Unhashable arguments
By default, all parameters to a cached function must be hashable.
Any parameter whose name begins with
_
will not be hashed. You can use
this as an "escape hatch" for parameters that are not hashable:
import streamlit as st
@st.cache_resource
def get_database_session(_sessionmaker, url):
# Create a database connection object that points to the URL.
return connection
s1 = get_database_session(create_sessionmaker(), DATA_URL_1)
# Actually executes the function, since this is the first time it was
# encountered.
s2 = get_database_session(create_sessionmaker(), DATA_URL_1)
# Does not execute the function. Instead, returns its previously computed
# value - even though the _sessionmaker parameter was different
# in both calls.
Example 4: Clearing a cache
A cached function's cache can be procedurally cleared:
import streamlit as st
@st.cache_resource
def get_database_session(_sessionmaker, url):
# Create a database connection object that points to the URL.
return connection
get_database_session.clear(_sessionmaker, "https://streamlit.io/")
# Clear the cached entry for the arguments provided.
get_database_session.clear()
# Clear all cached entries for this function.
Example 5: Custom hashing
To override the default hashing behavior, pass a custom hash function.
You can do that by mapping a type (e.g.
Person
) to a hash
function (
str
) like this:
import streamlit as st
from pydantic import BaseModel
class Person(BaseModel):
name: str
@st.cache_resource(hash_funcs={Person: str})
def get_person_name(person: Person):
return person.name
Alternatively, you can map the type's fully-qualified name
(e.g.
"__main__.Person"
) to the hash function instead:
import streamlit as st
from pydantic import BaseModel
class Person(BaseModel):
name: str
@st.cache_resource(hash_funcs={"__main__.Person": str})
def get_person_name(person: Person):
return person.name
Example 6: Async function
Await an async cached function from an async entry point:
import asyncio
import streamlit as st
@st.cache_resource
async def load_config():
await asyncio.sleep(1)
return {"env": "prod"}
async def main():
config = await load_config()
st.write(config)
asyncio.run(main())
st.cache_resource.clear
Clear all cache_resource caches.
Function signature
[source]
st.cache_resource.clear()
Example
In the example below, pressing the "Clear All" button will clear
all
cache_resource caches. i.e. Clears cached global resources from all functions decorated with
@st.cache_resource
.
Python
import streamlit as st
from transformers import BertModel
@st.cache_resource
def get_database_session(url):
# Create a database session object that points to the URL.
return session
@st.cache_resource
def get_model(model_type):
# Create a model of the specified type.
return BertModel.from_pretrained(model_type)
if st.button("Clear All"):
# Clears all st.cache_resource caches:
st.cache_resource.clear()
CachedFunc.clear
Clear the cached function's associated cache.
If no arguments are passed, Streamlit will clear all values cached for
the function. If arguments are passed, Streamlit will clear the cached
value for these arguments only.
Function signature
[source]
CachedFunc.clear(*args, **kwargs)
Parameters
*args
(Any)
Arguments of the cached functions.
**kwargs
(Any)
Keyword arguments of the cached function.
Examples
import streamlit as st
import time
@st.cache_data
def foo(bar):
time.sleep(2)
st.write(f"Executed foo({bar}).")
return bar
if st.button("Clear all cached values for `foo`", on_click=foo.clear):
foo.clear()
if st.button("Clear the cached value of `foo(1)`"):
foo.clear(1)
foo(1)
foo(2)
Using Streamlit commands in cached functions
Static elements
Since version 1.16.0, cached functions can contain Streamlit commands! For example, you can do this:
Python
from transformers import pipeline
@st.cache_resource
def load_model():
model = pipeline("sentiment-analysis")
st.success("Loaded NLP model from Hugging Face!") # 👈 Show a success message
return model
As we know, Streamlit only runs this function if it hasn’t been cached before. On this first run, the
st.success
message will appear in the app. But what happens on subsequent runs? It still shows up! Streamlit realizes that there is an
st.
command inside the cached function, saves it during the first run, and replays it on subsequent runs. Replaying static elements works for both caching decorators.
You can also use this functionality to cache entire parts of your UI:
Python
@st.cache_resource
def load_model():
st.header("Data analysis")
model = torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)
st.success("Loaded model!")
st.write("Turning on evaluation mode...")
model.eval()
st.write("Here's the model:")
return model
star
Tip
Want a new
st.cache_resource
feature or found a bug? Browse
open issues
and react with a 👍 on the initial post of the ones that matter to you. Your votes help us prioritize what to work on next.
arrow_back
Previous:
st.cache_data
arrow_forward
Next:
st.experimental_memo
forum
Still have questions?
Our
forums
are full of helpful information and Streamlit experts.
forum
Ask AI

## Related Notes
