package org.maplibre.mln;

import android.net.http.HttpException;
import android.net.http.UrlRequest;
import android.net.http.UrlResponseInfo;
import java.nio.ByteBuffer;

/**
 * Minimal {@link UrlRequest.Callback} bridge loaded into ART by
 * {@code storage/http_engine_transport.rs}.
 *
 * <p>Regenerate {@code url_request_bridge.dex} with
 * {@code mise -E target-android run generate:android-http-dex}.
 */
public final class UrlRequestBridge implements UrlRequest.Callback {
  public final long id;

  public UrlRequestBridge(long id) {
    this.id = id;
  }

  @Override
  public native void onRedirectReceived(
      UrlRequest request, UrlResponseInfo info, String newLocationUrl);

  @Override
  public native void onResponseStarted(UrlRequest request, UrlResponseInfo info);

  @Override
  public native void onReadCompleted(
      UrlRequest request, UrlResponseInfo info, ByteBuffer byteBuffer);

  @Override
  public native void onSucceeded(UrlRequest request, UrlResponseInfo info);

  @Override
  public native void onFailed(
      UrlRequest request, UrlResponseInfo info, HttpException error);

  @Override
  public native void onCanceled(UrlRequest request, UrlResponseInfo info);
}
