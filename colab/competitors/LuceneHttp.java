// Standalone Lucene over loopback HTTP. Uses only jars shipped with OpenSearch 2.19.1.
import java.io.*;
import java.net.*;
import java.nio.file.*;
import java.util.concurrent.*;
import com.sun.net.httpserver.HttpServer;
import com.fasterxml.jackson.core.*;
import org.apache.lucene.analysis.en.EnglishAnalyzer;
import org.apache.lucene.document.*;
import org.apache.lucene.index.*;
import org.apache.lucene.search.*;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.QueryBuilder;

public class LuceneHttp {
    public static void main(String[] args) throws Exception {
        var dir = FSDirectory.open(Path.of(args[0]));
        var analyzer = new EnglishAnalyzer();
        var sim = new BM25Similarity(0.036f, 0.75f);
        var config = new IndexWriterConfig(analyzer).setSimilarity(sim).setRAMBufferSizeMB(256);
        var json = new JsonFactory();
        int n = 0;
        try (var writer = new IndexWriter(dir, config);
             var parser = json.createParser(System.in)) {
            while (parser.nextToken() != null) {
                String id = parser.getText();
                if (parser.nextToken() != JsonToken.VALUE_STRING) throw new IOException("missing text");
                var doc = new Document();
                doc.add(new StoredField("id", id));
                doc.add(new TextField("all", parser.getText(), Field.Store.NO));
                writer.addDocument(doc);
                n++;
            }
            writer.forceMerge(1);
        }
        var reader = DirectoryReader.open(dir);
        if (n != Integer.parseInt(args[3]) || reader.numDocs() != n) throw new IOException("index size");
        var searcher = new IndexSearcher(reader);
        searcher.setSimilarity(sim);
        var server = HttpServer.create(new InetSocketAddress("127.0.0.1", Integer.parseInt(args[1])), 512);
        server.setExecutor(Executors.newFixedThreadPool(Integer.parseInt(args[2])));
        server.createContext("/", exchange -> {
            try (exchange) {
                if (exchange.getRequestMethod().equals("GET")) {
                    exchange.sendResponseHeaders(200, -1);
                    return;
                }
                String q;
                int k;
                try (var in = json.createParser(exchange.getRequestBody())) {
                    if (in.nextToken() != JsonToken.START_ARRAY) throw new IOException("expected [text,k]");
                    q = in.nextTextValue();
                    k = in.nextIntValue(-1);
                    in.skipChildren();
                }
                Query query = new QueryBuilder(analyzer).createBooleanQuery("all", q);
                var docs = searcher.search(query == null ? new MatchNoDocsQuery() : query, k);
                var stored = reader.storedFields();
                var bytes = new ByteArrayOutputStream();
                try (var out = json.createGenerator(bytes)) {
                    out.writeStartObject();
                    out.writeObjectFieldStart("hits");
                    out.writeArrayFieldStart("hits");
                    for (var hit : docs.scoreDocs) {
                        out.writeStartObject();
                        out.writeStringField("_id", stored.document(hit.doc).get("id"));
                        out.writeNumberField("_score", hit.score);
                        out.writeEndObject();
                    }
                    out.writeEndArray();
                    out.writeEndObject();
                    out.writeEndObject();
                }
                exchange.sendResponseHeaders(200, bytes.size());
                bytes.writeTo(exchange.getResponseBody());
            }
        });
        server.start();
    }
}
