"""One slower retry after the atomic runner restores a failed physical trial."""
from .atomic import BoundSkill


class MotionBackoffSkill(BoundSkill):
    def candidates(self, **arguments):
        self.retry=False
        self.failed_placement=None
        yield False
        if self.retry:
            yield True

    def execute_candidate(self, candidate, **arguments):
        c=self.controller
        changes=dict(smooth_action_profile='conservative',smooth_action_speed=.65,
                     smooth_action_contact_speed=.65,smooth_action_nav_speed=.5)
        missing=object()
        saved={k:getattr(c.args,k,missing) for k in changes}
        posture_flags=('centered_carry_experiment','direct_carry_departure_experiment',
                       'retain_carry_posture_experiment')
        saved_posture={k:getattr(c,k,missing) for k in posture_flags}
        clearance=getattr(c,'_retry_release_clearance',missing)
        avoid=getattr(c,'_retry_placement_avoid',missing)
        try:
            careful = (getattr(c,'holding_loaf',False)
                       and getattr(c,'_careful_payload_body',None) is not None
                       and getattr(c,'_careful_payload_body',None)==getattr(c,'object_name',None))
            if candidate or careful:
                for k,v in changes.items():setattr(c.args,k,v)
            if careful and not candidate:
                c.record(motion_backoff_continued=dict(
                    skill=self.name, object=c.object_name, settings=changes,
                    reason='retain the recovered grasp motion profile until release'))
            if candidate:
                if getattr(c,'holding_loaf',False):
                    c._careful_payload_body=c.object_name
                if self.name=='navigate':
                    # A slower repeat of the same extended carry pose can drop
                    # again. After checkpoint rollback, request the standard
                    # swept-checked loaded tuck rather than retaining that pose.
                    for key in posture_flags:setattr(c,key,False)
                    c._accepted_route=None
                    c.record(carry_retry_posture='checked loaded tuck; retained/centered optimizations disabled')
                if self.name=='place':c._retry_release_clearance=.005
                if self.failed_placement is not None:c._retry_placement_avoid=self.failed_placement.copy()
                c.record(motion_backoff=dict(skill=self.name,attempt=2,
                         reason='prior physical trial failed; checkpoint restored',settings=changes))
            return self.execute(**arguments)
        except RuntimeError as exc:
            reasons=(('Object dropped after clearing pickup support',
                      'Default carry transition lost tucked posture or bilateral grip')
                     if self.name=='navigate' else
                     ('Object dropped after clearing pickup support',
                      'Missing or ambiguous native table support:',
                      'Released object is not supported on destination table',
                      'Released object has not settled',
                      'Basket withdrawal failed:',
                      'Contact servo tracking error:'))
            import os
            if self.name in ('open_drawer', 'close_drawer') and os.environ.get('CES_DRAWER_BACKOFF', '1') != '0':
                reasons = (*reasons, 'Cabinet TCP tracking error:')
            self.retry=not candidate and any(reason in str(exc) for reason in reasons)
            if self.retry and 'Basket withdrawal failed:' in str(exc):
                self.failed_placement=c.destination_pose.copy()
            raise
        finally:
            for k,v in saved_posture.items():
                if v is missing:c.__dict__.pop(k,None)
                else:setattr(c,k,v)
            for k,v in saved.items():
                if v is missing:c.args.__dict__.pop(k,None)
                else:setattr(c.args,k,v)
            if clearance is missing:c.__dict__.pop('_retry_release_clearance',None)
            else:c._retry_release_clearance=clearance
            if avoid is missing:c.__dict__.pop('_retry_placement_avoid',None)
            else:c._retry_placement_avoid=avoid
