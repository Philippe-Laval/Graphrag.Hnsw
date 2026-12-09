using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw5
{
    public sealed partial class HnswIndex<T> : IDisposable
    {
        private SearchWorkspace RentSearchWorkspace(int requiredNodeCapacity)
        {
            SearchWorkspace workspace;

            if (_searchWorkspacePool.TryTake(out workspace!))
            {
                Interlocked.Decrement(
                    ref _pooledSearchWorkspaceCount);
            }
            else
            {
                workspace = new SearchWorkspace();
            }

            workspace.BeginSearch(requiredNodeCapacity);
            return workspace;
        }

        private void ReturnSearchWorkspace(SearchWorkspace workspace)
        {
            ArgumentNullException.ThrowIfNull(workspace);

            workspace.ResetForPool();

            int retainedCount = Interlocked.Increment(
                ref _pooledSearchWorkspaceCount);

            if (retainedCount <= _maximumPooledSearchWorkspaces)
            {
                _searchWorkspacePool.Add(workspace);
                return;
            }

            // The pool is full. Let this extra workspace be collected.
            Interlocked.Decrement(
                ref _pooledSearchWorkspaceCount);
        }

    }
}
