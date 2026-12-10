using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw2
{
    public sealed partial class HnswIndex<T> : IDisposable
    {
        /// <summary>
        /// Replaces the value stored in the node identified by <paramref name="nodeId"/>.
        /// The vector and graph links are left unchanged.
        /// </summary>
        public void ChangeValue(int nodeId, T newValue)
        {
            ThrowIfDisposed();

            _lock.EnterWriteLock();
            try
            {
                if (nodeId < 0 || nodeId >= _nodes.Count)
                    throw new ArgumentOutOfRangeException(nameof(nodeId), "Node ID is out of range.");
                _nodes[nodeId].Value = newValue;
            }
            finally
            {
                _lock.ExitWriteLock();
            }
        }

        /// <summary>
        /// Finds the first node whose value equals <paramref name="value"/>.
        /// This is a linear O(N) scan; it does not use the HNSW graph.
        /// </summary>
        /// <param name="value">The value to look for.</param>
        /// <param name="nodeId">The identifier of the first matching node, or -1 when none matches.</param>
        /// <param name="comparer">Optional equality comparer; the default comparer for <typeparamref name="T"/> is used when null.</param>
        /// <returns>True when a matching node is found; otherwise, false.</returns>
        public bool TryFindValue(T value, out int nodeId, IEqualityComparer<T>? comparer = null)
        {
            ThrowIfDisposed();

            comparer ??= EqualityComparer<T>.Default;

            _lock.EnterReadLock();

            try
            {
                for (int i = 0; i < _nodes.Count; i++)
                {
                    if (comparer.Equals(_nodes[i].Value, value))
                    {
                        nodeId = i;
                        return true;
                    }
                }

                nodeId = -1;
                return false;
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }

        /// <summary>
        /// Returns true when at least one node stores a value equal to <paramref name="value"/>.
        /// This is a linear O(N) scan.
        /// </summary>
        public bool Contains(T value, IEqualityComparer<T>? comparer = null) =>
            TryFindValue(value, out _, comparer);
    }
}
