"""Start the direct Lucene control using the same weighted documents as OpenSearch."""

import json
import subprocess
import urllib.request

from colab import fair_bench as fb


def target(ds, cpus, weighted):
    home = fb.OS_HOME
    lib = str(home / "lib/*")
    jdk = home / "jdk/bin"
    subprocess.run(
        [jdk / "javac", "-cp", lib, "-d", fb.WORK, "colab/competitors/LuceneHttp.java"], check=True
    )
    port = fb.free_port()
    url = f"http://127.0.0.1:{port}/"
    proc = subprocess.Popen(
        [
            "taskset",
            "-c",
            ",".join(map(str, cpus)),
            jdk / "java",
            "-Dsun.net.httpserver.nodelay=true",
            "-Xmx1g",
            "-cp",
            f"{fb.WORK}:{lib}",
            "LuceneHttp",
            fb.WORK / "index",
            str(port),
            str(len(cpus)),
            str(len(ds.catalogue)),
        ],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        for pid, text in weighted(ds.catalogue):
            proc.stdin.write((json.dumps(pid) + " " + json.dumps(text) + "\n").encode())
        proc.stdin.close()
        fb.wait_until(lambda: urllib.request.urlopen(url, timeout=3).status == 200, "Lucene", 1800, proc=proc)
        return proc, url, lambda q: [q, fb.K]
    except BaseException:
        fb.stop(proc)
        raise
