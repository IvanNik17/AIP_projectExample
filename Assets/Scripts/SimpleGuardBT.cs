using System;
using UnityEngine;
using UnityEngine.AI;

[RequireComponent(typeof(NavMeshAgent))]
public class SimpleGuardBT : MonoBehaviour
{
    [Header("Scene References")]
    public Transform player;
    public Transform[] patrolPoints;

    [Header("Sensors & Behavior Tuning")]
    public float visionRange = 12f;
    [Range(1f, 180f)] public float visionFov = 70f;
    public float lookDuration = 2.5f;
    public LayerMask obstacleMask;
    

    private NavMeshAgent _agent;
    private PlayerCubeMover _playerMover;
    private BTNode _root;

    private Vector3 _targetPos;
    private bool _hasTarget;
    private float _lookTimer;
    private int _patrolIndex;

    private enum Status { Success, Failure, Running }

    private abstract class BTNode
    {
        public abstract Status Tick();
        public virtual void Reset() { }
    }

    private class Selector : BTNode
    {
        private readonly BTNode[] _children;
        public Selector(params BTNode[] children) => _children = children;

        public override Status Tick()
        {
            foreach (BTNode child in _children)
            {
                Status status = child.Tick();
                if (status != Status.Failure)
                {
                    foreach (BTNode other in _children)
                    {
                        if (other != child) other.Reset();
                    }
                    return status;
                }
            }

            Reset();
            return Status.Failure;
        }

        public override void Reset()
        {
            foreach (BTNode child in _children)
            {
                child.Reset();
            }
        }
    }

    private class Sequence : BTNode
    {
        private readonly BTNode[] _children;
        private int _index;
        public Sequence(params BTNode[] children) => _children = children;

        public override Status Tick()
        {
            while (_index < _children.Length)
            {
                Status status = _children[_index].Tick();
                if (status == Status.Running) return Status.Running;
                if (status == Status.Failure)
                {
                    Reset();
                    return Status.Failure;
                }
                _index++;
            }

            Reset();
            return Status.Success;
        }

        public override void Reset()
        {
            _index = 0;
            foreach (BTNode child in _children)
            {
                child.Reset();
            }
        }
    }

    private class Leaf : BTNode
    {
        private readonly Func<Status> _tick;
        public Leaf(Func<Status> tick) => _tick = tick;
        public override Status Tick() => _tick();
    }

    private void Awake()
    {
        _agent = GetComponent<NavMeshAgent>();
        if (player != null)
        {
            _playerMover = player.GetComponent<PlayerCubeMover>();
        }

        _root = new Selector(
            new Sequence(new Leaf(CanSeeOrHear), new Leaf(Chase)),
            new Sequence(new Leaf(HasTarget), new Leaf(MoveToTarget), new Leaf(LookAround)),
            new Leaf(Patrol)
        );
    }

    private void Update()
    {
        if (player != null && _agent.isOnNavMesh)
        {
            _root.Tick();
        }
    }

    private Status CanSeeOrHear()
    {
        Debug.Log(_playerMover.IsPerchedOnPillar);

        if (_playerMover.IsPerchedOnPillar)
        {
            _hasTarget = false;
            if (_agent.isOnNavMesh)
            {
                _agent.ResetPath();
            }
            return Status.Failure;
        }


        Vector3 origin = transform.position + Vector3.up * 1.4f;


        Vector3 toPlayer = (player.position + Vector3.up * 0.5f) - origin;
        float dist = toPlayer.magnitude;

        Vector3 flatForward = new Vector3(transform.forward.x, 0f, transform.forward.z).normalized;
        Vector3 flatDir = new Vector3(toPlayer.x, 0f, toPlayer.z).normalized;

        bool seen = dist <= visionRange
            && Vector3.Angle(flatForward, flatDir) <= visionFov * 0.5f
            && !Physics.Raycast(origin, toPlayer.normalized, dist, obstacleMask);

        bool heard = _playerMover != null
            && _playerMover.CurrentNoiseRadius > 0f
            && Vector3.Distance(transform.position, player.position) <= _playerMover.CurrentNoiseRadius;

        if (!seen && !heard) return Status.Failure;

        if (seen)
        {
            _targetPos = player.position;
            _hasTarget = true;
        }

        return Status.Success;
    }

    private Status Chase()
    {
        if (CanSeeOrHear() == Status.Failure)
        {
            return Status.Failure;
        }

        _agent.updateRotation = true;
        _agent.SetDestination(player.position);
        return Status.Running;
    }

    private Status HasTarget()
    {
        return _hasTarget ? Status.Success : Status.Failure;
    }

    private Status MoveToTarget()
    {
        _agent.updateRotation = true;
        _agent.SetDestination(_targetPos);

        if (_agent.pathPending || _agent.remainingDistance > 0.7f)
        {
            return Status.Running;
        }

        _lookTimer = lookDuration;
        return Status.Success;
    }

    private Status LookAround()
    {
        _agent.updateRotation = false;
        _lookTimer -= Time.deltaTime;
        transform.Rotate(0f, 120f * Time.deltaTime, 0f);

        if (_lookTimer > 0f) return Status.Running;

        _hasTarget = false;
        _agent.updateRotation = true;
        return Status.Success;
    }

    private Status Patrol()
    {
        if (patrolPoints == null || patrolPoints.Length == 0) return Status.Failure;

        _agent.updateRotation = true;

        if (!_agent.pathPending && _agent.remainingDistance <= 0.6f)
        {
            _patrolIndex = (_patrolIndex + 1) % patrolPoints.Length;
        }

        _agent.SetDestination(patrolPoints[_patrolIndex].position);
        return Status.Running;
    }

    private void OnDrawGizmosSelected()
    {
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(transform.position, visionRange);

        Vector3 leftRay = Quaternion.Euler(0f, -visionFov * 0.5f, 0f) * transform.forward;
        Vector3 rightRay = Quaternion.Euler(0f, visionFov * 0.5f, 0f) * transform.forward;
        Gizmos.color = Color.red;
        Gizmos.DrawRay(transform.position + Vector3.up * 1.4f, leftRay * visionRange);
        Gizmos.DrawRay(transform.position + Vector3.up * 1.4f, rightRay * visionRange);

        if (_hasTarget)
        {
            Gizmos.color = Color.magenta;
            Gizmos.DrawSphere(_targetPos + Vector3.up * 0.5f, 0.35f);
        }
    }
}