using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6;

public sealed partial class HnswIndex<T> : IDisposable
{
    private int _activeCount;
    private int _deletedCount;

    /// <summary>
    /// Gets the number of nodes in the index.
    /// </summary>
    public int Count
    {
        get
        {
            ThrowIfDisposed();

            _lock.EnterReadLock();

            try
            {
                return _nodes.Count;
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }
    }

    /// <summary>
    /// Number of nodes that have not been logically deleted.
    /// </summary>
    public int ActiveCount
    {
        get
        {
            ThrowIfDisposed();

            _lock.EnterReadLock();

            try
            {
                return _activeCount;
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }
    }

    /// <summary>
    /// Number of logically deleted nodes.
    /// </summary>
    public int DeletedCount
    {
        get
        {
            ThrowIfDisposed();

            _lock.EnterReadLock();

            try
            {
                return _deletedCount;
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }
    }

    /// <summary>
    /// Gets the proportion of nodes marked as deleted.
    /// </summary>
    public double DeletedRatio
    {
        get
        {
            ThrowIfDisposed();

            _lock.EnterReadLock();

            try
            {
                return _nodes.Count == 0
                    ? 0
                    : (double)_deletedCount / _nodes.Count;
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }
    }

    /// <summary>
    /// Logically deletes a node.
    ///
    /// The node remains in the graph and may still be traversed during search,
    /// but it will not be returned as a result or selected as a new neighbor.
    /// </summary>
    /// <param name="nodeId">The identifier of the node to delete.</param>
    /// <returns>
    /// True when the node was deleted; false when it did not exist or had
    /// already been deleted.
    /// </returns>
    public bool Delete(int nodeId)
    {
        ThrowIfDisposed();

        _lock.EnterWriteLock();

        try
        {
            if ((uint)nodeId >= (uint)_nodes.Count)
            {
                return false;
            }

            Node node = _nodes[nodeId];

            if (node.IsDeleted)
            {
                return false;
            }

            node.IsDeleted = true;
            _activeCount--;
            _deletedCount++;

            return true;
        }
        finally
        {
            _lock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Gets whether the specified node is marked as deleted.
    /// </summary>
    /// <param name="nodeId">The identifier of the node to check.</param>
    /// <returns>true if the node is marked as deleted; otherwise, false.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The node identified by nodeId does not exist.</exception>
    public bool IsDeleted(int nodeId)
    {
        ThrowIfDisposed();

        _lock.EnterReadLock();

        try
        {
            if ((uint)nodeId >= (uint)_nodes.Count)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(nodeId),
                    nodeId,
                    "The node does not exist.");
            }

            return _nodes[nodeId].IsDeleted;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    /// <summary>
    /// Makes a logically deleted node visible again.
    ///
    /// Its original graph edges are retained, so restoration is inexpensive.
    /// </summary>
    /// <param name="nodeId">The identifier of the node to restore.</param>
    /// <returns><see langword="true"/> when the node is restored successfully; otherwise, <see langword="false"/>.</returns>
    public bool Restore(int nodeId)
    {
        ThrowIfDisposed();

        _lock.EnterWriteLock();

        try
        {
            if ((uint)nodeId >= (uint)_nodes.Count)
            {
                return false;
            }

            Node node = _nodes[nodeId];

            if (!node.IsDeleted)
            {
                return false;
            }

            node.IsDeleted = false;
            _deletedCount--;
            _activeCount++;

            return true;
        }
        finally
        {
            _lock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Creates a new index containing only active nodes.
    /// 
    /// Returning a new index is safer than mutating the existing index while readers may be using it.
    /// 
    /// Why rebuild from vectors instead of copying edges?
    /// Copying existing edges would preserve graph degradation and stale topology.
    /// Reinserting active vectors builds a new graph without tombstones and recalculates neighbor relationships.
    ///
    /// Node IDs are reassigned because the rebuilt index is dense. The returned
    /// mapping translates old node IDs to new node IDs.
    /// 
    /// One important consequence is that node IDs change during rebuilding. 
    /// External systems should either apply NodeIdMap after each rebuild or 
    /// use stable application identifiers stored in T rather than treating 
    /// the internal HNSW node ID as a permanent document ID.
    /// </summary>
    /// <param name="randomSeed">Optional random seed for reproducible rebuilds.</param>
    /// <returns>The result of the rebuild operation, including the new index and a mapping from old node IDs to new node IDs.</returns>    
    public HnswRebuildResult<T> Rebuild(
        int? randomSeed = null)
    {
        ThrowIfDisposed();

        List<RebuildItem> activeItems;

        _lock.EnterReadLock();

        try
        {
            activeItems =
                new List<RebuildItem>(_activeCount);

            for (int i = 0;
                 i < _nodes.Count;
                 i++)
            {
                Node node = _nodes[i];

                if (node.IsDeleted)
                {
                    continue;
                }

                activeItems.Add(
                    new RebuildItem(
                        node.Id,
                        node.Value,
                        (float[])node.Vector.Clone()));
            }
        }
        finally
        {
            _lock.ExitReadLock();
        }

        var rebuiltOptions = _options with
        {
            RandomSeed =
                randomSeed ?? _options.RandomSeed
        };

        var rebuilt = new HnswIndex<T>(
            _dimensions,
            _distanceMetric,
            rebuiltOptions);

        var nodeIdMap =
            new Dictionary<int, int>(
                activeItems.Count);

        try
        {
            foreach (RebuildItem item in activeItems)
            {
                int newNodeId = rebuilt.Add(
                    item.Value,
                    item.Vector);

                nodeIdMap.Add(
                    item.OldNodeId,
                    newNodeId);
            }

            return new HnswRebuildResult<T>(
                rebuilt,
                nodeIdMap);
        }
        catch
        {
            rebuilt.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Optional rebuild policy
    /// </summary>
    /// <param name="deletedRatioThreshold">The ratio of deleted nodes to total nodes that triggers a rebuild.</param>
    /// <param name="minimumDeletedNodes">The minimum number of deleted nodes required to consider a rebuild.</param>
    /// <returns><see langword="true"/> if the index should be rebuilt; otherwise, <see langword="false"/>.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when deletedRatioThreshold is not in the range (0, 1] or minimumDeletedNodes is negative.</exception>
    public bool ShouldRebuild(
            double deletedRatioThreshold = 0.20,
            int minimumDeletedNodes = 1_000)
    {
        ThrowIfDisposed();

        if (deletedRatioThreshold is <= 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(deletedRatioThreshold));
        }

        ArgumentOutOfRangeException.ThrowIfNegative(
            minimumDeletedNodes);

        _lock.EnterReadLock();

        try
        {
            if (_deletedCount < minimumDeletedNodes ||
                _nodes.Count == 0)
            {
                return false;
            }

            return (double)_deletedCount / _nodes.Count
                >= deletedRatioThreshold;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    private readonly record struct RebuildItem(
        int OldNodeId,
        T Value,
        float[] Vector);
}
